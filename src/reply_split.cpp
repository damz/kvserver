#include "reply_split.h"

namespace kv {

std::string token_text(const llama_vocab & vocab, int32_t token, bool special) {
    char buf[512];
    const int32_t n = llama_token_to_piece(&vocab, llama_token(token), buf, int32_t(sizeof buf), 0, special);
    return n > 0 ? std::string(buf, size_t(n)) : std::string();
}

LlamaReplyParser::LlamaReplyParser(std::shared_ptr<const common_chat_session> session, const llama_vocab * vocab, ThinkingMarkers markers)
    : session_(std::move(session)), vocab_(vocab), markers_(markers) {
    if (session_) {
        generation_prompt_ = common_chat_input_tokenize(vocab_, session_->generation_prompt());
    }
}

size_t LlamaReplyParser::reasoning_tokens(const std::vector<Token> & sampled) const {
    if (!markers_.known()) {
        return 0;
    }
    size_t count = 0;
    bool open = false;
    for (const Token id : sampled) {
        if (id == markers_.open) {
            open = true;
        } else if (id == markers_.close) {
            open = false;
        } else if (open) {
            count++;
        }
    }
    return count;
}

std::string LlamaReplyParser::raw(const std::vector<Token> & sampled) const {
    std::string text;
    for (const Token id : sampled) {
        text += token_text(*vocab_, id, true);
    }
    return text;
}

ParsedReply LlamaReplyParser::parse(const std::vector<Token> & sampled, bool partial) const {
    common_chat_input input;
    for (const Token id : sampled) {
        input.append(token_text(*vocab_, id, true), llama_token(id));
    }
    ParsedReply reply;
    if (!session_ || session_->parser().empty() || input.text.empty()) {
        reply.content = input.text;
        return reply;
    }
    common_chat_parser_params params;
    params.format = session_->format();
    params.generation_prompt = generation_prompt_;
    for (const bool as_partial : {partial, true}) {
        try {
            const common_chat_msg msg = common_chat_peg_parse(session_->parser(), input, as_partial, params);
            if (msg.empty()) {
                continue;
            }
            reply.content = msg.content_parts.empty() ? msg.content : msg.render_content();
            reply.reasoning = msg.reasoning_content;
            for (const common_chat_tool_call & call : msg.tool_calls) {
                reply.tool_calls.push_back(ToolCall{call.id, "function", {call.name, call.arguments}});
            }
            return reply;
        } catch (const std::exception &) {
            if (as_partial) {
                break;
            }
        }
    }
    // what the parser cannot read: the text without the model's markers (a lone turn header is nothing yet)
    reply.unparsed = !partial;
    for (const Token id : sampled) {
        reply.content += token_text(*vocab_, id, false);
    }
    return reply;
}

}   // namespace kv

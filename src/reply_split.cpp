#include "reply_split.h"

namespace kv {

std::string token_text(const llama_vocab & vocab, int32_t token, bool special) {
    char buf[512];
    const int32_t n = llama_token_to_piece(&vocab, llama_token(token), buf, int32_t(sizeof buf), 0, special);
    return n > 0 ? std::string(buf, size_t(n)) : std::string();
}

ReplySplitter::ReplySplitter(const common_chat_params & applied) :
    parser_(applied.parser), format_(applied.format), generation_prompt_(applied.generation_prompt) {}

std::pair<std::string, std::string> ReplySplitter::split(const llama_vocab & vocab, const std::vector<int32_t> & sampled,
                                                         std::string * raw) const {
    common_chat_input input;
    for (const int32_t id : sampled) {
        input.append(token_text(vocab, id, true), llama_token(id));
    }
    if (raw) {
        *raw = input.text;
    }
    if (parser_.empty() || input.text.empty()) {
        return {input.text, std::string()};
    }
    common_chat_parser_params params;
    params.format = format_;
    params.generation_prompt = common_chat_input_tokenize(&vocab, generation_prompt_);
    for (const bool partial : {false, true}) {
        try {
            const common_chat_msg msg = common_chat_peg_parse(parser_, input, partial, params);
            if (msg.empty()) {
                continue;
            }
            const std::string answer = msg.content_parts.empty() ? msg.content : msg.render_content();
            return {answer, msg.reasoning_content};
        } catch (const std::exception &) {
            if (partial) {
                break;
            }
        }
    }
    return {input.text, std::string()};
}

}   // namespace kv

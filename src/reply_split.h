// reply_split.h - splits what a model wrote into the answer, its thinking and its tool calls, with the
// model's own parser: the PEG grammar the common library builds for the model's template (the one
// llama-server uses). For Inkling the model writes blocks, `<|message_model|><|content_thinking|>...<|end_message|>`,
// `<|message_model|><|content_text|>...<|end_message|>` and
// `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`, and ends
// the turn with `<|content_model_end_sampling|>`.
#pragma once

#include "common/chat.h"
#include "llama.h"

#include <memory>
#include <string>
#include <vector>

#include "engine.h"

namespace kv {

// The text of one token; `special`: the model's special tokens are written as their text ("<|content_text|>")
std::string token_text(const llama_vocab & vocab, int32_t token, bool special);

// The parser of one applied prompt: it depends on the template and on the options of the request
// (tools, response format), not on the messages. Immutable: any thread may call parse().
class LlamaReplyParser final : public ReplyParser {
public:
    // `session` may be null: a model whose template has no parser. The raw text is then the answer.
    LlamaReplyParser(std::shared_ptr<const common_chat_session> session, const llama_vocab * vocab);

    // The parser gets the text of the sampled tokens together with their ids: the markers are
    // recognised by their ids, so the same words in ordinary text are not mistaken for them. An output
    // that is not complete is parsed as the partial output it is; a complete one that the parser refuses
    // is tried as a partial one. What the parser cannot read at all is returned as the answer.
    ParsedReply parse(const std::vector<Token> & sampled, bool partial) const override;

    // what the tokens decode to, the model's markers included
    std::string raw(const std::vector<Token> & sampled) const;

private:
    std::shared_ptr<const common_chat_session> session_;
    const llama_vocab * vocab_;
    common_chat_input generation_prompt_;
};

}   // namespace kv

// reply_split.h - splits what a model wrote into the answer and its thinking, with the model's own
// parser: the PEG grammar the common library builds for the model's template (the one llama-server
// uses). For Inkling the model writes blocks, `<|message_model|><|content_thinking|>...<|end_message|>`
// and `<|message_model|><|content_text|>...<|end_message|>`, and ends the turn with
// `<|content_model_end_sampling|>`.
#pragma once

#include "common/chat.h"
#include "llama.h"

#include <string>
#include <utility>
#include <vector>

namespace kv {

// The text of one token; `special`: the model's special tokens are written as their text ("<|content_text|>")
std::string token_text(const llama_vocab & vocab, int32_t token, bool special);

class ReplySplitter {
public:
    ReplySplitter() = default;
    // Takes the parser of an applied prompt: it depends on the template and its options, not on the messages.
    explicit ReplySplitter(const common_chat_params & applied);

    bool has_parser() const { return !parser_.empty(); }

    // `sampled`: the ids the model sampled, in order. The parser gets their text together with their
    // ids: the markers are recognised by their ids, so the same words in ordinary text are not mistaken
    // for them (with the text alone the parser finds nothing). A reply cut off at max_tokens is not a
    // complete output: it is then parsed as the partial output it is. Returns {answer, thinking}; `raw`
    // gets what the model wrote, markers included. Without a parser for the model the raw text is the answer.
    std::pair<std::string, std::string> split(const llama_vocab & vocab, const std::vector<int32_t> & sampled, std::string * raw = nullptr) const;

private:
    common_peg_arena parser_;
    common_chat_format format_ = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    std::string generation_prompt_;
};

}   // namespace kv

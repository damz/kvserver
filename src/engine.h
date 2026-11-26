// engine.h - what the service needs from a model backend: rendering, contexts, state and generation.
//
// Thread-safety: implementations are NOT thread-safe. Service holds its global engine mutex around
// every call, so an engine never sees two calls at once. Implementations may still be called from
// different threads over time (one at a time).
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "types.h"

namespace kv {

using Token = int32_t;
using ContextId = uint64_t;   // 0 = no context

struct Generation {
    std::vector<Token> tokens;   // the tokens the model sampled, in order
    std::string text;            // what they decode to, the model's markers included
    std::string content;         // the reply
    std::string reasoning;       // the model's thinking before the reply, if it wrote any
    bool stopped_at_limit = false;   // true: max_tokens reached, false: end-of-generation token
    size_t held = 0;                 // tokens the context holds when the call returns
    double feed_ms = 0;              // time spent processing `new_tokens` (prompt processing)
    double generate_ms = 0;          // time spent sampling after that
};

// Why create_context() failed.
enum class EngineError { no_memory, engine };

class EngineException : public std::runtime_error {
public:
    EngineException(EngineError error, const std::string & what) : std::runtime_error(what), error(error) {}
    EngineError error;
};

// What the service needs to plan VRAM: the limiting resource, as one budget.
struct MemoryPicture {
    bool known = false;      // false: fixed/per_token are not available, only try-and-see works
    size_t available = 0;    // bytes free for new contexts
    size_t fixed = 0;        // bytes any context costs
    size_t per_token = 0;    // extra bytes per token of context capacity
};

class Engine {
public:
    virtual ~Engine() = default;

    // ---- pure: no context involved ----
    // Identifies tokenizer, template and model; a session stores it and refuses tokens or states that
    // were produced by another engine.
    virtual std::string tag() const = 0;
    virtual uint32_t max_context_tokens() const = 0;
    // Tokens to reserve after the generated tokens for the template's end-of-turn marker.
    virtual uint32_t closing_headroom() const = 0;
    // The conversation up to the assistant turn that is about to be generated, rendered with the model's
    // chat template and tokenized: the prompt of a session that has no tokens yet.
    virtual std::vector<Token> render_prompt(const std::vector<Message> & messages) = 0;
    // The prompt of the next turn of a session that has tokens. `prefix` is the session's token stream: what
    // the context holds plus the pending token, up to and including the reply at `last_reply` in `messages`.
    // It is used as it is (tokenizing the reply's text again would not give the model's sampled ids: the
    // model may sample the turn header and a channel tag itself, and sampled pieces can merge). The result
    // is `prefix` followed by the tokens of everything the template renders after that reply: its
    // end-of-turn marker, the messages after it, the generation prompt. nullopt when the reply is not
    // found in the rendering.
    virtual std::optional<std::vector<Token>> continue_prompt(const std::vector<Message> & messages, size_t last_reply,
                                                              const std::vector<Token> & prefix) = 0;

    // ---- contexts ----
    // One context holds exactly one sequence (id 0) and nothing else.
    virtual MemoryPicture memory_picture() = 0;
    virtual size_t context_bytes(ContextId ctx) = 0;
    // Throws EngineException(no_memory) when the context does not fit; any other failure is `engine`.
    virtual ContextId create_context(uint32_t n_ctx) = 0;
    virtual void free_context(ContextId ctx) = 0;
    virtual uint32_t context_capacity(ContextId ctx) = 0;

    // ---- state ----
    // Discards whatever the context holds and feeds `tokens` as positions 0..n-1. The logits of
    // the last token are available to a continue_generation() call that follows immediately.
    virtual void prefill(ContextId ctx, const std::vector<Token> & tokens) = 0;
    virtual std::vector<uint8_t> save_state(ContextId ctx) = 0;
    // Parses a serialized sequence state: true when it holds exactly n_tokens tokens at positions
    // 0..n_tokens-1 (a sliding-window part may be truncated at its front). `why` explains a refusal.
    virtual bool state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) = 0;
    // Replaces the context's sequence with the state. The service calls it only after state_matches().
    virtual bool load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) = 0;
    // true when the live sequence of the context holds exactly n_tokens tokens.
    virtual bool context_holds(ContextId ctx, size_t n_tokens) = 0;
    // Empties the context and loads `state` into it. Afterwards the context is what a fresh one would be
    // after load_state(): the cells start again at the beginning of the cache. The service calls it only
    // after state_matches().
    virtual bool reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) = 0;

    // ---- generation ----
    // Feeds `new_tokens` after the sequence (positions continue where the sequence ends), then
    // generates up to `params.max_tokens` tokens. The last sampled token is NOT fed: it is pending
    // and is the first token of the next call. A serialized state carries no logits and a recurrent
    // state cannot be rolled back, so this is the only way a restored context ever gets logits.
    // `new_tokens` may be empty directly after prefill() of the same context, never after a restore.
    // Generation::held is the number of tokens the context holds afterwards.
    virtual Generation continue_generation(ContextId ctx, const std::vector<Token> & new_tokens, const GenParams & params) = 0;
};

}   // namespace kv

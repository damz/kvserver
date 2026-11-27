// engine.h - what the service needs from a model backend: rendering, contexts, state, and generation
// in steps (one evaluation for several contexts, then one sampled token per context).
//
// Thread-safety: implementations are NOT thread-safe. Service calls an engine from its engine thread
// only. A ReplyParser is the exception: it is immutable and may be used from any thread.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "types.h"

namespace kv {

using Token = int32_t;
using ContextId = uint64_t;   // 0 = no context
using SamplerId = uint64_t;   // 0 = no sampler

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
    size_t total = 0;        // bytes of the limiting device, 0 when unknown
};

// The attention bias of a prompt evaluation of this model is cells x tokens x 24 heads in F32, and the
// library reserves it for the whole capacity when it creates a context: 14.7 GB for a micro-batch of 512
// at 300,000 cells. A micro-batch of kBiasCellTokens / n_ctx tokens keeps it at about 1 GiB.
inline constexpr uint64_t kBiasCellTokens = (uint64_t(1) << 26) / 6;
inline constexpr uint32_t kMicroBatchStep = 8;

// The micro-batch of a context of n_ctx cells: at most `ceiling` (--ubatch), a multiple of
// kMicroBatchStep, at least kMicroBatchStep.
inline uint32_t micro_batch_for(uint32_t n_ctx, uint32_t ceiling) {
    const uint64_t fit = n_ctx > 0 ? kBiasCellTokens / n_ctx : ceiling;
    const uint64_t stepped = std::max<uint64_t>(kMicroBatchStep, fit / kMicroBatchStep * kMicroBatchStep);
    return uint32_t(std::min<uint64_t>(ceiling, stepped));
}

// Splits what the model sampled into the answer, its thinking and its tool calls.
class ReplyParser {
public:
    virtual ~ReplyParser() = default;
    // `partial`: the output is not complete (still being generated, or cut off). Never throws: output
    // that the parser cannot read is returned as content.
    virtual ParsedReply parse(const std::vector<Token> & sampled, bool partial) const = 0;
    // How many of the sampled tokens are thinking: the tokens inside the model's thinking blocks, without
    // the markers that open and close a block.
    virtual size_t reasoning_tokens(const std::vector<Token> & sampled) const = 0;
};

// A rendered prompt and what belongs to it: the parser of the reply and what the sampler needs to
// constrain it (the engine's own data, opaque here).
struct Prompt {
    std::vector<Token> tokens;
    std::shared_ptr<const ReplyParser> parser;
    std::shared_ptr<const void> constraint;
};

// One piece of work of one context in an evaluation: `n` tokens that follow what the context holds.
struct Feed {
    ContextId ctx = 0;
    const Token * tokens = nullptr;
    size_t n = 0;
    bool logits = false;   // keep the logits of the last token for sample()
};

// The part of a session's state that is not append-only: the cells of the sliding window and the
// recurrent state (164 MiB for Inkling, at every depth). The full-attention cells never change once
// written, so a context that still holds the cells [0, held) goes back to the point where it held
// `held` tokens by loading this snapshot and dropping the cells from `held` on. A snapshot is only
// good for a context that holds those cells: it is not a state that a new context can start from.
struct Snapshot {
    std::vector<uint8_t> data;   // host copy; what is written to disk. Empty when the snapshot lives on the device only
    size_t held = 0;             // tokens the context held when the snapshot was taken
    // not 0: the engine also keeps a copy on the device (the newest of its context), which loads faster.
    // Valid only while the engine says so; the host copy is always good.
    uint64_t device_id = 0;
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
    // chat template and tokenized: the prompt of a session that has no tokens yet. `generate` false: the
    // conversation as a session stores it, without the generation prompt.
    virtual Prompt render_prompt(const std::vector<Message> & messages, const PromptOptions & options, bool generate = true) = 0;
    // The prompt of the next turn of a session that has tokens. `prefix` is the session's token stream: what
    // the context holds plus the pending token, up to and including the message at `last_reply` in `messages`
    // (a reply of the model, or the last message of a history that was stored without a reply).
    // It is used as it is (tokenizing the reply's text again would not give the model's sampled ids: the
    // model may sample the turn header and a channel tag itself, and sampled pieces can merge). The result
    // is `prefix` followed by the tokens of everything the template renders after that message: its
    // end-of-turn marker (what the prefix does not end with already), the messages after it, and with
    // `generate` the generation prompt. nullopt when the message is not found in the rendering.
    virtual std::optional<Prompt> continue_prompt(const std::vector<Message> & messages, size_t last_reply,
                                                  const std::vector<Token> & prefix, const PromptOptions & options, bool generate = true) = 0;
    // Identifies what the options put into the part of a prompt that a session keeps (for Inkling: the
    // declaration of the tools at the start of the prompt). Two sets of options with the same key render
    // every stored conversation to the same tokens, so a session continues from its state; with another
    // key the whole conversation is rendered and processed again. Empty for options that add nothing.
    virtual std::string prompt_key(const PromptOptions & options) = 0;
    virtual bool is_end(Token token) const = 0;         // the model's end-of-generation tokens
    // false: the engine cannot tell where the model's thinking begins and ends, so it cannot enforce
    // GenParams::thinking_budget.
    virtual bool thinking_budget_supported() const = 0;
    // How many tokens of a prompt one evaluation of the context should take while other sessions wait
    // for their turn: its micro-batch, which shrinks with the capacity (micro_batch_for).
    virtual uint32_t prefill_chunk(ContextId ctx) = 0;
    // true: decode() evaluates the contexts of one call in a single batch (their results then depend
    // on what shares the batch); false: one after the other.
    virtual bool batches() const = 0;

    // ---- contexts ----
    // One context holds exactly one sequence and nothing else.
    virtual MemoryPicture memory_picture() = 0;
    virtual size_t context_bytes(ContextId ctx) = 0;
    // Throws EngineException(no_memory) when the context does not fit; any other failure is `engine`.
    virtual ContextId create_context(uint32_t n_ctx) = 0;
    virtual void free_context(ContextId ctx) = 0;
    virtual uint32_t context_capacity(ContextId ctx) = 0;
    // The capacity a context gets when `n_ctx` tokens are asked for (an engine with fixed slots answers
    // the slot size).
    virtual uint32_t capacity_for(uint32_t n_ctx) const = 0;

    // ---- state ----
    virtual void clear(ContextId ctx) = 0;   // the context holds nothing afterwards
    // clear(), then every token in evaluations of the engine's own size. Blocks until it is done.
    virtual void prefill(ContextId ctx, const std::vector<Token> & tokens) = 0;
    virtual std::vector<uint8_t> save_state(ContextId ctx) = 0;
    // Parses a serialized sequence state: true when it holds exactly n_tokens tokens at positions
    // 0..n_tokens-1 (a sliding-window part may be truncated at its front). `why` explains a refusal.
    virtual bool state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) = 0;
    // Replaces the context's sequence with the state. The service calls it only after state_matches().
    virtual bool load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) = 0;
    // true when the live sequence of the context holds exactly n_tokens tokens.
    virtual bool context_holds(ContextId ctx, size_t n_tokens) = 0;
    virtual size_t held(ContextId ctx) = 0;   // tokens the context holds
    // Empties the context and loads `state` into it. Afterwards the context is what a fresh one would be
    // after load_state(): the cells start again at the beginning of the cache. The service calls it only
    // after state_matches().
    virtual bool reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) = 0;

    // ---- snapshots: rollback in place ----
    // The snapshot of what the context holds now. Cheap and independent of the depth for this model.
    // `host` false: the caller only needs it until the context takes the next snapshot, so an engine that
    // can keep a copy on the device leaves out the host copy (`data` is empty then, 2 ms instead of 100).
    virtual std::shared_ptr<const Snapshot> snapshot(ContextId ctx, bool host = true) = 0;
    // Puts the context back to the point of the snapshot: loads it, then drops the cells from snap.held
    // on. Afterwards the context holds exactly snap.held tokens. It refuses (false, `why`) when the
    // context does not hold the cells [0, snap.held) of the snapshot, and then the context is unusable
    // until it is cleared or loaded.
    virtual bool rollback(ContextId ctx, const Snapshot & snap, std::string & why) = 0;

    // ---- generation, in steps ----
    // One evaluation: every feed's tokens are appended to its context (positions continue where the
    // sequence ends). At most one feed per context. A serialized state carries no logits and a
    // recurrent state cannot be rolled back, so a restored context gets logits only by being fed.
    virtual void decode(std::span<const Feed> feeds) = 0;
    virtual SamplerId create_sampler(const Prompt & prompt, const GenParams & params) = 0;
    virtual void free_sampler(SamplerId sampler) = 0;
    // The next token of the context, from the logits of its last decode() with `logits` set. Valid
    // once per such decode, and before the next decode() of any context.
    virtual Token sample(ContextId ctx, SamplerId sampler) = 0;
};

}   // namespace kv

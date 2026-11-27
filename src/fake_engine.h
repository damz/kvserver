// fake_engine.h - the engine the tests run against. No model, no GPU: byte tokens, a fixed chat
// layout, deterministic "generation" and exact VRAM accounting, so that every path of the service
// (tiers, growth, eviction, failed validation of a state, streaming, tool calls) can be tested in
// milliseconds.
//
// The fake model: the reply is a list of words that is a function of the whole sequence and of the
// sampling parameters. With tools in the request and a last user message "CALL <name> <json>", the
// reply is that tool call. With `channels`, the first half of the words is thinking.
#pragma once

#include <map>

#include "engine.h"

namespace kv {

struct FakeEngineConfig {
    size_t vram_bytes = size_t(4096) << 20;       // emulated VRAM
    size_t fixed_bytes = size_t(256) << 20;       // cost of any context, whatever its size
    size_t bytes_per_token = size_t(128) << 10;   // extra cost per token of capacity
    uint32_t max_context_tokens = 65536;
    bool corrupt_states = false;                  // test hook: saved states claim one token too many
    bool debug_feed = false;                      // the same test hooks as the real engine
    bool verify_state = false;
    bool channels = false;                        // the first half of every reply is reported as thinking
    uint32_t prefill_chunk = 64;                  // tokens of a prompt per evaluation
    bool depth_micro_batch = false;               // true: prefill_chunk shrinks with the capacity, as in the real engine
    uint32_t step_us = 0;                         // test hook: every evaluation takes this long
    uint32_t slot_context_tokens = 0;             // not 0: every context has this capacity, like a slot of a shared context
    size_t snapshot_pad_bytes = 0;                // a snapshot carries this many bytes of padding (a real one is 164 MiB)
    bool snapshot_device = false;                 // snapshots also have a "device copy", the newest of each context
};

class FakeEngine : public Engine {
public:
    explicit FakeEngine(FakeEngineConfig config = {});

    std::string tag() const override;
    uint32_t max_context_tokens() const override;
    uint32_t closing_headroom() const override;
    Prompt render_prompt(const std::vector<Message> & messages, const PromptOptions & options, bool generate) override;
    std::optional<Prompt> continue_prompt(const std::vector<Message> & messages, size_t last_reply, const std::vector<Token> & prefix,
                                          const PromptOptions & options, bool generate) override;
    std::string prompt_key(const PromptOptions & options) override;
    bool is_end(Token token) const override;
    bool thinking_budget_supported() const override { return true; }
    uint32_t prefill_chunk(ContextId ctx) override;
    bool batches() const override { return false; }

    MemoryPicture memory_picture() override;
    size_t context_bytes(ContextId ctx) override;
    ContextId create_context(uint32_t n_ctx) override;
    void free_context(ContextId ctx) override;
    uint32_t context_capacity(ContextId ctx) override;
    uint32_t capacity_for(uint32_t n_ctx) const override { return cfg_.slot_context_tokens ? cfg_.slot_context_tokens : n_ctx; }

    void clear(ContextId ctx) override;
    void prefill(ContextId ctx, const std::vector<Token> & tokens) override;
    std::vector<uint8_t> save_state(ContextId ctx) override;
    bool state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) override;
    bool load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) override;
    bool context_holds(ContextId ctx, size_t n_tokens) override;
    size_t held(ContextId ctx) override;
    bool reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) override;
    std::shared_ptr<const Snapshot> snapshot(ContextId ctx, bool host = true) override;
    bool rollback(ContextId ctx, const Snapshot & snap, std::string & why) override;

    void decode(std::span<const Feed> feeds) override;
    SamplerId create_sampler(const Prompt & prompt, const GenParams & params) override;
    void free_sampler(SamplerId sampler) override;
    Token sample(ContextId ctx, SamplerId sampler) override;

    // exposed for tests
    size_t live_contexts() const { return contexts_.size(); }
    size_t live_samplers() const { return samplers_.size(); }
    size_t used_bytes() const { return used_; }          // emulated VRAM in use now
    size_t peak_used_bytes() const { return peak_used_; } // the most it was in use since the start or reset_peak()
    void reset_peak() { peak_used_ = used_; }
    std::vector<ContextId> live_ids() const;   // ascending
    uint64_t evaluations() const { return evaluations_; }   // decode() calls so far
    uint64_t snapshots_taken() const { return snapshots_taken_; }
    uint64_t rollbacks() const { return rollbacks_; }
    uint64_t device_rollbacks() const { return device_rollbacks_; }   // rollbacks that used the device copy
    uint64_t full_reloads() const { return full_reloads_; }           // reload_state() calls
    // test hook: the next rollback() fails and leaves the context empty
    void break_rollback() { break_rollback_ = true; }
    // test hook, as if the chat layout had changed: the next continue_prompt() does not find the reply, and the
    // full rendering that follows renders every assistant message differently from what was sampled
    void lose_the_reply() { lose_reply_ = true; garble_ = true; }
    // test hook: the next reload_state() empties the context and fails, as if what was loaded back did not
    // fit it; the service then promotes the session from memory instead
    void break_reload() { break_reload_ = true; }
    static std::vector<Token> tokenize(std::string_view text);
    static std::string detokenize(const std::vector<Token> & tokens);

private:
    struct Ctx {
        uint32_t n_ctx = 0;
        std::vector<Token> tokens;
        bool logits = false;   // the last decode() of this context asked for them
        uint64_t device_id = 0;   // the snapshot whose "device copy" the context has
        std::vector<uint8_t> device_data;
    };
    struct Sampler {
        GenParams params;
        std::string forced;        // a reply the prompt decided (a tool call); empty: the words
        bool planned = false;
        std::vector<Token> plan;
        size_t next = 0;
    };
    Ctx & at(ContextId ctx);
    size_t cost(uint32_t n_ctx) const;
    Prompt prompt_of(std::vector<Token> tokens, const std::vector<Message> & messages, const PromptOptions & options) const;
    std::vector<Token> plan(const Ctx & c, const Sampler & s) const;

    FakeEngineConfig cfg_;
    std::map<ContextId, Ctx> contexts_;
    std::map<SamplerId, Sampler> samplers_;
    size_t used_ = 0;
    size_t peak_used_ = 0;
    ContextId next_id_ = 1;
    SamplerId next_sampler_ = 1;
    uint64_t evaluations_ = 0;
    bool lose_reply_ = false;
    bool garble_ = false;
    bool break_reload_ = false;
    bool break_rollback_ = false;
    uint64_t snapshots_taken_ = 0;
    uint64_t rollbacks_ = 0;
    uint64_t device_rollbacks_ = 0;
    uint64_t full_reloads_ = 0;
    uint64_t next_device_id_ = 1;
};

}   // namespace kv

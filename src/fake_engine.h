// fake_engine.h - the engine Stage 1 runs against. No model, no GPU: byte tokens, a fixed chat
// layout, deterministic "generation" and exact VRAM accounting, so that every path of the service
// (tiers, growth, eviction, failed validation of a state) can be tested in milliseconds.
#pragma once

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
    bool channels = false;                       // the first half of every reply is reported as thinking
};

class FakeEngine : public Engine {
public:
    explicit FakeEngine(FakeEngineConfig config = {});

    std::string tag() const override;
    uint32_t max_context_tokens() const override;
    uint32_t closing_headroom() const override;
    std::vector<Token> render_prompt(const std::vector<Message> & messages) override;
    std::optional<std::vector<Token>> continue_prompt(const std::vector<Message> & messages, size_t last_reply,
                                                      const std::vector<Token> & prefix) override;

    MemoryPicture memory_picture() override;
    size_t context_bytes(ContextId ctx) override;
    ContextId create_context(uint32_t n_ctx) override;
    void free_context(ContextId ctx) override;
    uint32_t context_capacity(ContextId ctx) override;

    void prefill(ContextId ctx, const std::vector<Token> & tokens) override;
    std::vector<uint8_t> save_state(ContextId ctx) override;
    bool state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) override;
    bool load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) override;
    bool context_holds(ContextId ctx, size_t n_tokens) override;
    bool reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) override;

    Generation continue_generation(ContextId ctx, const std::vector<Token> & new_tokens, const GenParams & params) override;

    // exposed for tests
    size_t live_contexts() const { return contexts_.size(); }
    std::vector<ContextId> live_ids() const;   // ascending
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
    };
    Ctx & at(ContextId ctx);
    size_t cost(uint32_t n_ctx) const;

    FakeEngineConfig cfg_;
    std::map<ContextId, Ctx> contexts_;
    size_t used_ = 0;
    ContextId next_id_ = 1;
    bool lose_reply_ = false;
    bool garble_ = false;
    bool break_reload_ = false;
};

}   // namespace kv

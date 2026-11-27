// store.h - the durable record of the sessions: <root>/<id>/meta.json and, when a serialized state
// is parked on disk, <root>/<id>/state.bin. Everything is written with write_file_atomic().
#pragma once

#include "engine.h"
#include "util.h"

namespace kv {

// Describes a serialized state: its length and its SHA-256, whichever tier holds it.
struct StateRef {
    uint64_t bytes = 0;
    std::string sha256;
    Json to_json() const;
    friend bool operator==(const StateRef &, const StateRef &) = default;
};

// A snapshot that is stored next to the state of a session (snapshots/<held>.bin).
struct SnapshotRef {
    size_t held = 0;
    uint64_t bytes = 0;
    std::string sha256;
    bool pinned = false;
    bool compaction = false;
    Json to_json() const;
};

struct Usage {
    int64_t prompt_tokens = 0;   // prompt tokens of every continuation, cached ones included
    int64_t generation_tokens = 0;
    int64_t cached_tokens = 0;   // prompt tokens that were already in the cache
    int64_t reasoning_tokens = 0;   // of the generation tokens: the thinking
    int64_t requests = 0;        // continuations
    Json to_json() const;
};

// The content of meta.json. Messages are the authority; tokens and hash_state derive from them
// (tokens through the engine's template, the hash state through the etag stream) and are stored so
// that neither has to be recomputed. `held` is always at most tokens.size().
struct SessionData {
    static constexpr int kVersion = 1;

    std::string id;
    std::string created_at;
    std::string updated_at;
    uint32_t context_tokens = 0;
    std::vector<Json> messages;
    std::vector<Token> tokens;   // the whole token stream of the conversation, end-of-turn markers included
    size_t held = 0;            // tokens[0, held) are what the KV state covers; tokens[held..) are fed first next time
    Sha256State hash_state;
    std::string etag;
    Usage usage;
    Tier tier = Tier::none;   // informative on disk: the live tier is derived again at startup
    std::optional<StateRef> state;   // set while a serialized state of the current tokens exists
    std::string engine;       // Engine::tag() that produced tokens and states
    std::string prompt_key;   // Engine::prompt_key() of the options that rendered the tokens; empty: they added nothing
    // The options the tokens were rendered with: {"tools", "tool_choice", "parallel_tool_calls", "thinking_effort"}.
    // Null in a record written before they were kept.
    Json options;
    // Where a prefix of the messages ends in the tokens: tokens[0, n_tokens) is the stream of the first
    // n_messages messages, and the stream of a longer conversation with the same beginning can be built on it.
    struct TurnEnd {
        size_t n_messages = 0;
        size_t n_tokens = 0;
    };
    std::vector<TurnEnd> turn_ends;   // ascending
    std::string last_stop_reason;   // how the last committed reply ended: stop | length | tool_calls | cancelled; empty: no reply yet
    std::vector<SnapshotRef> snapshots;   // the snapshots written to disk; ascending by held
    std::vector<Json> history;   // the last transitions of the session's state: {at, event, from, to, kv_tokens, context_tokens, detail}

    Json to_json() const;
};

class Store {
public:
    explicit Store(fs::path root);

    fs::path session_dir(const std::string & id) const;

    // creates <root>/<id>; throws when it exists already or cannot be created
    void create_session(const std::string & id) const;
    // names of the session directories, sorted
    std::vector<std::string> list_sessions() const;

    void write_meta(const SessionData & data) const;
    // nullopt (and `why`) when the record cannot be trusted: unreadable, wrong version, malformed
    std::optional<SessionData> read_meta(const std::string & id, std::string & why) const;

    std::vector<uint8_t> read_state(const std::string & id) const;   // throws when there is no file
    void write_state(const std::string & id, std::span<const uint8_t> data) const;
    void remove_state(const std::string & id) const;
    std::vector<uint8_t> read_snapshot(const std::string & id, size_t held) const;   // throws when there is no file
    void write_snapshot(const std::string & id, size_t held, std::span<const uint8_t> data) const;
    void remove_snapshot(const std::string & id, size_t held) const;
    // the `held` of every snapshot file of the session
    std::vector<size_t> list_snapshots(const std::string & id) const;
    void remove_session(const std::string & id) const;   // the whole directory

private:
    fs::path root_;
};

StateRef describe_state(std::span<const uint8_t> state);

}   // namespace kv

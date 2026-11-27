// service.h - the sessions: tiers, persistence, the scheduler of the turns and the hash-checked
// continuation. Independent of HTTP: every failure is an ApiError.
//
// The KV lifecycle is manual. A state changes its tier, a context its capacity and a session its
// existence only by an explicit call (PATCH, DELETE), with three documented exceptions: the write of
// every state to disk at a graceful shutdown, the loss of a state that cannot be kept (a damaged
// state file, a turn cancelled while its prompt was processed without --canonical-state), and the
// deletion of an empty session that nothing touched for --empty-session-ttl-seconds. Nothing is
// evicted, promoted or grown on behalf of a request: a request that needs it fails and says what to do.
//
// Resident sessions: at most --max-resident sessions hold a context in VRAM (a live Session::ctx).
// Every operation that would create one more context for a session that has none (a first turn, a
// promotion, PUT messages on a session without context, a fork in vram) is refused with 409 vram_full,
// whose details list the residents. A session in memory, on disk or without a state holds no VRAM.
// Every transition is recorded in the session's history.
//
// Threads. One engine thread (EngineThread) makes every call into the engine and every change to a
// session. Public methods hand their work to it and wait. A generation is not one call: it is a Turn
// that the engine thread advances in rounds, one evaluation per round for all active turns, so several
// sessions generate at once and a request for another session waits for one round at most.
//
// Locks:
//   Session::mutex    one per session. Readers (GET) take it shared from any thread; the engine thread
//                     takes it unique while it changes the session's fields.
//   registry_mutex_   guards the id -> session map.
//   Turn::mutex       guards what a turn shares with the thread that waits for it.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine.h"
#include "engine_thread.h"
#include "headers.h"
#include "prefix_cache.h"
#include "prompt_order.h"
#include "store.h"
#include "validate.h"

namespace kv {

struct ServiceConfig {
    bool state_moves = true;              // --state-moves on|off
    // --canonical-state (on by default): every turn continues from a restored state, so what a turn
    // computes does not depend on where the state was before (a live context and a restored one differ
    // in the numerics above the sliding window). The state is the snapshot of the turn's start, loaded
    // back in place: 164 MiB at every depth. The tier never changes.
    bool canonical_state = true;
    Limits limits;
    // Sessions that hold a context in VRAM at once; the operation that would make one more resident is
    // refused with 409 vram_full. 0: no limit. kv-server defaults to 1 (--max-resident).
    size_t max_resident = 0;
    // The one exception to the manual lifecycle besides the shutdown write: a session with no messages,
    // no tokens and no state that nothing has touched for this long is deleted. 0: never.
    double empty_session_ttl_s = 0;
    double empty_session_min_age_s = 5.0;   // a session untouched for less than this is never deleted
    size_t max_active = 4;                // turns that are evaluated at once; the others wait
    size_t max_queue = 64;                // turns that may wait; beyond: 429 queue_full
    double queue_timeout_s = 120.0;       // a turn that waited this long fails with 503 overloaded
    uint32_t prefill_chunk = 0;           // prompt tokens per evaluation; 0: the engine's choice
    uint64_t memory_budget = 0;           // bytes of serialized states in RAM; beyond: 409 memory_full. 0: no limit
    uint64_t disk_budget = 0;             // bytes of state files; beyond: 409 disk_full. 0: no limit
    double shutdown_grace_s = 10.0;       // turns in flight get this long after a stop signal
    // Checkpoints: snapshots (the sliding-window cells and the recurrent state) of earlier points of a
    // session's token stream, kept in host RAM. A live context goes back to one by loading it and
    // dropping the later full-attention cells; a conversation whose end changes (PUT messages), a
    // cancelled turn and an ephemeral turn use it. See snapshot_policy.h for what is kept.
    size_t checkpoints_per_session = 8;                 // the newest turn starts kept besides the thinned older ones; 0: none are kept
    uint64_t checkpoint_budget = uint64_t(16) << 30;    // bytes of all checkpoints; the oldest go first
    uint32_t checkpoint_interval = 0;                   // tokens between two checkpoints while a prompt is processed; 0: none of these
    uint32_t checkpoint_session_share = 50;             // percent of the budget that the checkpoints of one session may hold
    // The states of the prefixes that sessions share (the declaration of the tools): a new session, or
    // one that is processed again, starts from one instead of processing the prefix. Off unless a budget is set.
    PrefixCacheConfig prefix_cache;
};

// What a turn is asked to do: new messages for one session, under an etag precondition.
struct TurnRequest {
    std::string request_id;
    std::string session;
    std::optional<std::string> etag;
    std::optional<std::vector<ETag>> if_match;
    std::vector<Message> messages;
    GenParams gen;
    PromptOptions options;
    Priority priority = Priority::normal;
    // false: the turn is ephemeral. Its messages and its reply are not stored, and when it ends the
    // context holds the state of its start again: the session is what it was before the request.
    bool commit = true;
    // true: the snapshot of the start of this turn is pinned. It is kept until the session is deleted
    // or the budget is exhausted by pinned snapshots alone.
    bool pin = false;
};

// One generation, from the request to the committed reply. Created by Service::submit().
class Turn {
public:
    // ---- for the thread that waits ----
    // Blocks until the turn has passed its preconditions and has its context (returns), or failed
    // before that (throws the ApiError).
    void wait_started();
    // Blocks until the turn has sampled more than `have` tokens, is over, or `timeout` passed. Copies
    // the tokens beyond `have` to `out`. Returns true when the turn is over.
    bool wait_tokens(size_t have, std::chrono::milliseconds timeout, std::vector<Token> & out);
    // Valid after wait_tokens() returned true: the response body. Throws the ApiError of a turn that failed.
    Json result();
    void cancel() { cancelled_.store(true); }
    bool cancelled() const { return cancelled_.load(); }
    // The id of tool call `index` of this turn's reply: the same for every caller.
    std::string tool_call_id(size_t index);

    // valid after wait_started()
    struct Start {
        std::string session;
        std::string state_source;   // reused | moved | reprefilled
        size_t prompt_tokens = 0;
        size_t cached_tokens = 0;
        uint32_t context_tokens = 0;
    };
    const Start & start() const { return start_; }
    const std::shared_ptr<const ReplyParser> & parser() const { return parser_; }
    const TurnRequest & request() const { return request_; }

private:
    friend class Service;
    explicit Turn(TurnRequest request) : request_(std::move(request)) {}

    TurnRequest request_;
    std::atomic<bool> cancelled_{false};

    std::mutex mutex_;
    std::condition_variable cv_;
    bool started_ = false;
    bool done_ = false;
    std::exception_ptr error_;
    std::vector<Token> sampled_;
    std::vector<std::string> call_ids_;
    Start start_;
    std::shared_ptr<const ReplyParser> parser_;
    Json result_;
};

using TurnPtr = std::shared_ptr<Turn>;

// The options of a prompt as a session keeps them in its record, and back.
Json options_json(const PromptOptions & options);
PromptOptions options_from(const Json & stored);

// Cuts `text` before the first stop string. Returns true when one was found.
bool cut_at_stop(std::string & text, const std::vector<std::string> & stop);
// How much of `text` may be shown while more text can follow: not the tail that could be the
// beginning of a stop string.
size_t safe_length(const std::string & text, const std::vector<std::string> & stop);

class Service {
public:
    Service(Engine & engine, Store & store, ServiceConfig config);
    ~Service();

    // Loads the sessions found on disk. Call once before serving.
    void open();
    // New turns are refused from now on (503); turns in flight are cancelled after the grace period.
    void begin_shutdown();
    // Ends every turn and writes every live state to disk. Call once after the HTTP server has stopped.
    void shutdown();
    size_t session_count() const;
    size_t turns_in_flight() const { return in_flight_.load(); }
    const Limits & limits() const { return cfg_.limits; }
    const ServiceConfig & config() const { return cfg_; }
    // tests only: the stored token stream of a session
    std::vector<Token> session_tokens(const std::string & id);

    Json create_session(const CreateSessionRequest & request);   // 201, the session resource
    Json list_sessions();                                        // 200
    Json get_session(const std::string & id);                    // 200
    void delete_session(const std::string & id);                 // 204; a turn of the session is cancelled first
    // Cancels the turns of the session (the one that generates, and those that wait) and returns the
    // session once they have ended. 409 not_generating when the session has no turn.
    Json cancel_turns(const std::string & id);
    // PUT /sessions/{id}/messages: the conversation is replaced, nothing is generated. The KV state is
    // cut back to the nearest checkpoint inside the token prefix that the old and the new conversation
    // share; what follows it is processed by the next continuation. 200, the session.
    Json replace_messages(const std::string & id, const ReplaceMessagesRequest & request, const std::optional<std::vector<ETag>> & if_match);
    // POST /sessions/{id}/fork: a new session with a copy of the messages and of the KV state, in vram. 201.
    Json fork(const std::string & id, const ForkRequest & request, const std::optional<std::vector<ETag>> & if_match);
    Json patch_session(const std::string & id, const PatchSessionRequest & request);   // 200, the updated resource
    // `if_match` is the parsed If-Match header: nullopt when the header is absent, an empty list
    // when it is present and empty (which, per RFC 9110, never matches).
    Json continuation(const std::string & id, const ContinuationRequest & request,
                      const std::optional<std::vector<ETag>> & if_match);   // 200

    // Queues a turn. Throws 429 queue_full or 503 shutting_down. Everything else is reported by the turn.
    TurnPtr submit(TurnRequest request);
    // Deletes the sessions that are empty (no messages, no tokens, no state), idle for the configured
    // time and not in use. Returns their ids. Called by the sweeper thread; public for the tests.
    std::vector<std::string> sweep_empty_sessions();
    Json stats();   // GET /stats
    Json prefix_cache_status();                     // GET /prefix-cache
    size_t prefix_cache_clear();                    // DELETE /prefix-cache: the number of entries removed
    void prefix_cache_remove(const std::string & id);   // DELETE /prefix-cache/{id}; 404 when there is none

private:
    struct Session {
        std::shared_mutex mutex;     // guards every member below
        SessionData data;
        ContextId ctx = 0;           // live context: tier vram
        std::vector<uint8_t> blob;   // serialized state in host RAM: tier memory
        bool on_disk = false;        // state.bin corresponds to `data`: tier disk
        bool busy = false;           // a turn is running on it: not moved, not resized, not deleted
        std::chrono::steady_clock::time_point last_used = std::chrono::steady_clock::now();   // last call that changed or used it
        // A serialized state of the first `held` tokens of data.tokens. Lost at a restart.
        struct Checkpoint {
            size_t held = 0;
            std::shared_ptr<const Snapshot> snapshot;   // null: only on disk, read when it is needed
            uint64_t bytes = 0;
            uint64_t made = 0;       // order of creation, over all sessions
            bool pinned = false;
            bool compaction = false; // the boundary after the opening system messages
            bool on_disk = false;    // snapshots/<held>.bin holds it
            std::string sha256;      // of the file, when on_disk
        };
        std::vector<Checkpoint> checkpoints;   // ascending by `held`
        Tier tier() const {
            if (ctx) return Tier::vram;
            // A session that was never fed anything has no state to hold and nothing to restore: it is
            // ready to continue, which is what "vram" means. Its context is created by its first turn.
            if (data.tokens.empty()) return Tier::vram;
            if (!blob.empty()) return Tier::memory;
            if (on_disk) return Tier::disk;
            return Tier::none;
        }
    };
    using SessionPtr = std::shared_ptr<Session>;

    // Engine-thread view of a turn.
    struct Work {
        TurnPtr turn;
        enum class Phase { waiting, prefill, decode } phase = Phase::waiting;
        std::chrono::steady_clock::time_point queued_at;
        std::chrono::steady_clock::time_point started_at;
        SessionPtr s;
        Prompt prompt;                 // tokens: the whole stream the context has to hold before sampling
        std::string prompt_key;        // Engine::prompt_key() of the request's options
        size_t next = 0;               // prompt.tokens[next..] are still to be fed
        SamplerId sampler = 0;
        std::vector<Token> sampled;
        Token pending = 0;             // sampled, to be fed by the next evaluation
        bool has_pending = false;
        bool stop_hit = false;
        std::string end;               // not empty: the turn is over, for this reason
        std::shared_ptr<const Snapshot> pre_snapshot;            // the snapshot of the turn's start: where an ended turn goes back to
        std::shared_ptr<const std::vector<uint8_t>> pre_state;   // a full state: only for an ephemeral turn that rewinds the context
        size_t compaction_mark = 0;    // the boundary after the opening system messages, when a mark takes it
        bool rewound = false;          // start() cut the context back to a snapshot below what the record holds
        double t_snapshot = 0;         // ms: snapshot and canonical load at the start
        std::vector<size_t> marks;     // positions in prompt.tokens where a checkpoint is taken while the prompt is processed
        std::vector<Session::Checkpoint> fresh;   // the checkpoints taken at the marks: they join the session when the turn commits
        size_t reused = 0;             // tokens of the prompt that the context covered when the turn began to feed it
        size_t common = SIZE_MAX;      // prefix_mismatch: how many tokens the prompt shares with the stored stream
        bool fed = false;              // the context no longer holds what the record says
        uint32_t skipped = 0;          // rounds in which another prompt took the chunk (prompt_order.h)
        // the prefix cache (prefix_cache.h)
        size_t cache_boundary = 0;                      // the end of the prefix this prompt may store; 0: none
        std::vector<size_t> cache_marks;                // rungs and the boundary, where the context goes through a snapshot and back
        std::vector<PrefixCache::Rung> cache_rungs;     // the snapshots taken at the rungs so far (and inherited ones)
        PrefixCache::EntryPtr cache_source;             // the entry the context was started from
        bool cache_loaded = false;                      // the context holds a state of the cache, not what the record says
        size_t cache_hit_tokens = 0;
        bool cache_whole = false;
        std::string cache_created;                      // id of the entry this turn stored
        double t_cache = 0;                             // ms: lookup, state load and rollback
        bool created_context = false;  // the session had no context before this turn
        StateSource source = StateSource::reused;
        size_t held_before = 0;
        bool prefix_mismatch = false;
        double t_seat = 0, t_prefill = 0;
        std::chrono::steady_clock::time_point decode_started;
    };
    using WorkPtr = std::shared_ptr<Work>;
    enum class StartOutcome { started, blocked };

    SessionPtr find(const std::string & id) const;
    [[noreturn]] static void not_found(const std::string & id);
    [[noreturn]] static void precondition_required();
    [[noreturn]] static void precondition_failed(bool disagree);
    // 409 vram_full: the engine has no room (`limit` false) or --max-resident is reached (`limit` true).
    // The details list the resident sessions.
    [[noreturn]] void vram_full(bool limit);
    Json residents_json() const;
    size_t resident_count() const;
    // Throws vram_full when one more resident session would exceed --max-resident. Call it before
    // creating a context for a session that has none.
    void require_resident_slot();
    [[noreturn]] static void session_busy(const std::string & id);

    Json resource(const Session & s) const;
    Json summary(const Session & s) const;
    void persist(Session & s);
    // Appends a transition to the session's history: what happened, the tier before and after.
    void record(Session & s, const std::string & event, Tier from, const std::string & detail = {});
    uint64_t ram_bytes() const;    // serialized states in RAM
    uint64_t disk_bytes() const;   // state files

    // Tier moves, on the engine thread, under the session's unique lock.
    ContextId create_context(uint32_t n_ctx);   // 409 vram_full when it does not fit: nothing is evicted
    void discard_context(Session & s);     // frees the live context
    void ensure_blob(Session & s);         // memory: the serialized state in RAM
    void ensure_on_disk(Session & s);      // disk: the serialized state in state.bin
    void drop_copies(Session & s);         // a parked copy failed verification: remove every copy
    bool restore_into(ContextId ctx, const std::vector<uint8_t> & state, size_t n_tokens,
                      const std::optional<StateRef> & record, std::string & why);
    std::string promote(Session & s);                       // PATCH vram; returns how the state got there
    void resize(Session & s, uint32_t context_tokens);      // PATCH context_tokens
    bool refill_context(Session & s, ContextId ctx, const std::vector<uint8_t> & state);
    void check_precondition(const Session & s, const std::optional<std::string> & etag, const std::optional<std::vector<ETag>> & if_match) const;
    [[noreturn]] static void not_resident(Tier tier);

    // Checkpoints, on the engine thread.
    void add_checkpoint(Session & s, size_t held, std::shared_ptr<const Snapshot> snapshot, bool pinned = false, bool compaction = false);
    void thin_checkpoints(Session & s, size_t head);           // the policy of snapshot_policy.h
    std::vector<int> checkpoint_classes(const Session & s, size_t head) const;
    void enforce_checkpoint_budget(Session & s);
    void drop_checkpoint(Session & s, size_t index);           // also its file
    void forget_all_checkpoints(Session & s);
    // The snapshot of a checkpoint, read from disk when it is not in RAM. nullptr (and the checkpoint is
    // dropped) when the file is gone or does not match.
    std::shared_ptr<const Snapshot> checkpoint_snapshot(Session & s, size_t index);
    void write_checkpoints(Session & s);                       // the ones not on disk yet
    void sync_snapshot_refs(Session & s, SessionData & data) const;
    uint64_t checkpoint_disk_bytes() const;
    void forget_checkpoints_after(Session & s, size_t held);   // those of more than `held` tokens
    uint64_t checkpoint_bytes() const;
    // Loads into the session's context the largest checkpoint of at most `at_most` tokens, or empties
    // the context. Returns the tokens the context holds afterwards. Does not touch the record.
    size_t rewind_context(Session & s, size_t at_most);

    // The scheduler, on the engine thread.
    bool round();
    StartOutcome start(Work & w);
    void after_feed(Work & w, bool logits);
    void finish(const WorkPtr & w, const std::string & reason);
    void fail(const WorkPtr & w, std::exception_ptr error);
    void abandon(Work & w);   // the turn ends without a reply: the context goes back to the record
    uint32_t chunk(ContextId ctx) const;

    // The prefix cache, on the engine thread.
    // The tokens at the start of `prompt` that every prompt with these options shares (the declaration of the tools).
    size_t prefix_boundary(const PromptOptions & options, const std::string & key, const std::vector<Token> & prompt);
    // Starts the empty context of `w` from the entry that covers most of its prompt; plans the marks of the rest.
    void seat_from_cache(Work & w, const PromptOptions & options);
    // The context goes through a snapshot and back (so that a prefix does not depend on whether it was cached), and at the boundary the state is stored.
    void run_cache_mark(Work & w);

    Engine & engine_;
    Store & store_;
    const ServiceConfig cfg_;
    const std::string model_tag_;
    mutable std::mutex registry_mutex_;
    std::map<std::string, SessionPtr> sessions_;

    std::deque<WorkPtr> waiting_;
    std::vector<WorkPtr> active_;
    std::atomic<size_t> queued_{0};
    std::atomic<size_t> in_flight_{0};   // turns that were submitted and have not ended
    std::atomic<bool> stopping_{false};
    std::chrono::steady_clock::time_point stop_at_;
    uint64_t rounds_ = 0;
    uint64_t checkpoints_made_ = 0;

    struct Counters {
        uint64_t turns = 0, failed = 0, cancelled = 0;
        uint64_t reused = 0, moved = 0, reprefilled = 0;
        uint64_t prompt_tokens = 0, cached_tokens = 0, prefill_tokens = 0, completion_tokens = 0;
        uint64_t states_lost = 0;
        uint64_t queue_rejections = 0, queue_timeouts = 0;
        double prefill_s = 0, decode_s = 0, decode_wall_s = 0;
        uint64_t evaluations = 0;
    } counters_;

    std::unique_ptr<PrefixCache> prefix_;
    std::map<std::string, std::vector<Token>> boundary_probe_;   // by prompt key: the prompt of the options with a probe message

    // The sweeper of empty sessions: wakes up on a period and hands the sweep to the engine thread.
    void sweeper_loop();
    void stop_sweeper();
    void erase_session(const SessionPtr & s);   // engine thread: registry, context, files
    std::thread sweeper_;
    std::mutex sweeper_mutex_;
    std::condition_variable sweeper_cv_;
    bool sweeper_stop_ = false;

    EngineThread thread_;   // last: it runs round(), which uses everything above
};

// Frees a context unless it was handed over to a session (keep = true).
struct CtxGuard {
    Engine & engine;
    ContextId ctx;
    bool keep = false;
    ~CtxGuard() {
        if (!keep && ctx) {
            engine.free_context(ctx);
        }
    }
};

}   // namespace kv

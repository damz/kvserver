// service.h - the sessions: tiers, persistence, the engine mutex, the LRU policy and the hash-checked
// continuation. Independent of HTTP: every failure is an ApiError.
//
// Locks (always taken in this order, never the reverse):
//   engine_mutex_     one mutating operation at a time. Every engine call happens under it.
//   Session::mutex    one per session. Readers (GET) take it shared; the operation that changes the
//                     session takes it unique while it touches the session's fields. It is released
//                     during long engine work (generation), so a GET never waits for a generation: it
//                     returns the state before the turn.
//   registry_mutex_   guards the id -> session map only.
// While a thread holds engine_mutex_ it is the only writer, so it may read a session's immutable
// snapshot fields without that session's lock (never while another writer could exist).
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "engine.h"
#include "headers.h"
#include "store.h"
#include "validate.h"

namespace kv {

enum class EvictPolicy { lru, never };

struct ServiceConfig {
    bool state_moves = true;              // --state-moves on|off
    EvictPolicy evict = EvictPolicy::lru; // --evict lru|never
    // --canonical-state (on by default): every turn continues from a restored state, so what a turn
    // computes does not depend on where the state was before (a live context and a restored one differ
    // in the numerics above the sliding window). Costs one state copy per turn.
    bool canonical_state = true;
    Limits limits;
};

class Service {
public:
    Service(Engine & engine, Store & store, ServiceConfig config);

    // Loads the sessions found on disk. Call once before serving.
    void open();
    // Parks every live state on disk. Call once after the HTTP server has stopped.
    void shutdown();
    size_t session_count() const;
    const Limits & limits() const { return cfg_.limits; }
    // tests only: the stored token stream of a session
    std::vector<Token> session_tokens(const std::string & id);

    Json create_session(const CreateSessionRequest & request);   // 201, the session resource
    Json list_sessions();                                        // 200
    Json get_session(const std::string & id);                    // 200
    void delete_session(const std::string & id);                 // 204
    Json patch_session(const std::string & id, Tier target);     // 200, the updated resource
    // `if_match` is the parsed If-Match header: nullopt when the header is absent, an empty list
    // when it is present and empty (which, per RFC 9110, never matches).
    Json continuation(const std::string & id, const ContinuationRequest & request,
                      const std::optional<std::vector<ETag>> & if_match);   // 200

private:
    struct Session {
        std::shared_mutex mutex;     // guards every member below
        SessionData data;
        ContextId ctx = 0;           // live context: tier vram
        std::vector<uint8_t> blob;   // serialized state in host RAM: tier memory
        bool on_disk = false;        // state.bin corresponds to `data`: tier disk
        uint64_t last_used = 0;      // LRU stamp
        Tier tier() const {
            if (ctx) return Tier::vram;
            // A session that was never fed anything has no state to hold and nothing to restore: it is
            // ready to continue, which is what "vram" means.
            if (data.tokens.empty()) return Tier::vram;
            if (!blob.empty()) return Tier::memory;
            if (on_disk) return Tier::disk;
            return Tier::none;
        }
    };
    using SessionPtr = std::shared_ptr<Session>;

    SessionPtr find(const std::string & id) const;
    [[noreturn]] static void not_found(const std::string & id);
    [[noreturn]] static void precondition_required();
    [[noreturn]] static void precondition_failed(bool disagree);
    [[noreturn]] void vram_full() const;

    Json resource(const Session & s) const;
    Json summary(const Session & s) const;
    void persist(Session & s);
    void touch(Session & s) { s.last_used = ++clock_; }

    // Tier moves. The caller holds engine_mutex_ and the session's unique lock.
    void discard_context(Session & s);     // frees the live context
    void ensure_blob(Session & s);         // memory: the serialized state in RAM
    void ensure_on_disk(Session & s);      // disk: the serialized state in state.bin
    void drop_copies(Session & s);         // a parked copy failed verification: remove every copy
    bool restore_into(ContextId ctx, const std::vector<uint8_t> & state, size_t n_tokens,
                      const std::optional<StateRef> & record, std::string & why);
    void promote(Session & s, std::vector<std::string> & evicted);

    // VRAM planning. `keep` is the session being served: it is never evicted.
    std::vector<SessionPtr> evictable(const Session * keep) const;
    size_t live_bytes(const std::vector<SessionPtr> & sessions) const;   // VRAM held by their contexts
    void evict(Session & s, std::vector<std::string> & evicted);
    ContextId make_room_and_create(uint32_t n_ctx, const Session * keep, std::vector<std::string> & evicted);
    void free_with_room(Session & s, uint32_t n_ctx, std::vector<std::string> & evicted);
    StateSource seat(Session & s, uint32_t capacity, std::vector<std::string> & evicted, bool & grown, bool & grow_by_copy);
    // The session has no live context, or needs a larger one: create one, and restore a parked state into it.
    StateSource seat_parked(Session & s, uint32_t capacity, std::vector<std::string> & evicted, bool & grown, bool & grow_by_copy);

    Engine & engine_;
    Store & store_;
    const ServiceConfig cfg_;
    mutable std::mutex registry_mutex_;
    std::map<std::string, SessionPtr> sessions_;
    std::mutex engine_mutex_;
    uint64_t clock_ = 0;   // LRU clock, under engine_mutex_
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

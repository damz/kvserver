#include "service.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kv {

namespace {

constexpr size_t kHistoryEntries = 32;
// Retry-After of a refusal that another client's call can lift (a parked session, a finished turn).
constexpr int kCapacityRetrySeconds = 1;

Json messages_json(const std::vector<Json> & messages) {
    Json out = Json::array();
    for (const Json & m : messages) {
        out.push_back(m);
    }
    return out;
}

}   // namespace

Service::Service(Engine & engine, Store & store, ServiceConfig config)
    : engine_(engine), store_(store), cfg_(std::move(config)), model_tag_(engine.tag()),
      prefix_([&] {
          PrefixCacheConfig c = cfg_.prefix_cache;
          c.engine_tag = model_tag_;
          return std::make_unique<PrefixCache>(std::move(c));
      }()),
      thread_([this] { return round(); }) {}

Service::~Service() { stop_sweeper(); }

// ---- lifecycle --------------------------------------------------------------------------------

void Service::open() {
    prefix_->open();
    for (const std::string & id : store_.list_sessions()) {
        std::string why;
        std::optional<SessionData> data = store_.read_meta(id, why);
        if (!data) {
            log_line("session " + id + " is skipped: " + why);
            continue;
        }
        // The record is the authority: its etag must be reproducible from its messages.
        if (data->id != id || etag_of(data->messages) != data->etag) {
            log_line("session " + id + " is skipped: the record is inconsistent (id or etag does not match its messages)");
            continue;
        }
        const bool had_state = data->state.has_value();
        auto s = std::make_shared<Session>();
        s->data = std::move(*data);
        const Tier recorded = s->data.tier;
        bool usable = s->data.engine == engine_.tag() && s->data.tokens.size() <= s->data.context_tokens;
        if (!usable) {
            log_line("session " + id + ": its tokens and state were not made by this engine; they are rebuilt when needed");
            s->data.tokens.clear();
            s->data.held = 0;
            s->data.state.reset();
            s->data.prompt_key.clear();
            s->data.turn_ends.clear();
        }
        const fs::path state_file = store_.session_dir(id) / "state.bin";
        if (s->data.state) {
            const std::optional<Digest> digest = sha256_file(state_file);
            const bool ok = file_bytes(state_file) == s->data.state->bytes && digest && to_hex(*digest) == s->data.state->sha256;
            if (ok) {
                s->on_disk = true;
            } else {
                log_line("session " + id + ": state.bin is missing or does not match its record; the state is lost");
                s->data.state.reset();
            }
        }
        // The snapshots written next to the state: the ones whose file is whole come back, on disk only
        // (they are read when a rollback needs them). Any other file is removed.
        {
            const std::vector<size_t> files = store_.list_snapshots(id);
            for (const SnapshotRef & ref : s->data.snapshots) {
                const bool whole = std::binary_search(files.begin(), files.end(), ref.held) &&
                                   file_bytes(store_.session_dir(id) / "snapshots" / (std::to_string(ref.held) + ".bin")) == ref.bytes &&
                                   ref.held <= s->data.held && ref.held > 0 && usable;
                if (!whole) {
                    continue;
                }
                Session::Checkpoint c;
                c.held = ref.held;
                c.bytes = ref.bytes;
                c.made = ++checkpoints_made_;
                c.pinned = ref.pinned;
                c.compaction = ref.compaction;
                c.on_disk = true;
                c.sha256 = ref.sha256;
                s->checkpoints.push_back(std::move(c));
            }
            for (const size_t held : files) {
                const bool kept = std::any_of(s->checkpoints.begin(), s->checkpoints.end(), [&](const Session::Checkpoint & c) { return c.held == held; });
                if (!kept) {
                    store_.remove_snapshot(id, held);
                }
            }
        }
        // A state.bin without a record describing it belongs to an earlier turn of the session.
        if (!s->on_disk && file_exists(state_file)) {
            store_.remove_state(id);
        }
        // A state that was in VRAM or RAM when the process ended without a shutdown is gone.
        const bool tier_changed = s->tier() != recorded;
        if (tier_changed) {
            record(*s, usable ? "startup" : "engine_changed", recorded,
                   s->tier() == Tier::none ? "the state did not survive the last run" : "");
        }
        if (tier_changed || !usable || had_state != s->data.state.has_value()) {
            s->data.tier = s->tier();
            store_.write_meta(s->data);
        }
        const std::scoped_lock reg(registry_mutex_);
        sessions_[id] = std::move(s);
    }
    if (cfg_.empty_session_ttl_s > 0) {
        sweeper_ = std::thread([this] { sweeper_loop(); });
    }
}

void Service::begin_shutdown() {
    stop_sweeper();
    stop_at_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(int64_t(cfg_.shutdown_grace_s * 1000.0));
    stopping_.store(true);
    thread_.wake();
}

void Service::shutdown() {
    stop_sweeper();
    stopping_.store(true);
    // every turn ends: a waiting one is refused, a running one is cancelled and commits what it has
    std::vector<TurnPtr> turns = thread_.run([this] {
        std::vector<TurnPtr> all;
        for (const WorkPtr & w : waiting_) {
            all.push_back(w->turn);
        }
        for (const WorkPtr & w : active_) {
            all.push_back(w->turn);
        }
        return all;
    });
    for (const TurnPtr & turn : turns) {
        turn->cancel();
    }
    thread_.wake();
    for (const TurnPtr & turn : turns) {
        std::vector<Token> ignored;
        while (!turn->wait_tokens(SIZE_MAX, std::chrono::milliseconds(100), ignored)) {
            thread_.wake();
        }
    }
    // the one transition the server makes on its own: every state that is not on disk is written there
    thread_.run([this] {
        std::vector<SessionPtr> all;
        {
            const std::scoped_lock reg(registry_mutex_);
            for (const auto & [id, s] : sessions_) {
                all.push_back(s);
            }
        }
        prefix_->close();
        for (const SessionPtr & s : all) {
            try {
                const std::unique_lock lk(s->mutex);
                const Tier before = s->tier();
                if (s->ctx || !s->blob.empty()) {
                    ensure_on_disk(*s);
                } else {
                    write_checkpoints(*s);
                }
                discard_context(*s);
                s->blob.clear();
                s->blob.shrink_to_fit();
                if (s->tier() != before) {
                    record(*s, "shutdown", before);
                }
                persist(*s);
            } catch (const std::exception & e) {
                log_line("shutdown: session " + s->data.id + " keeps its record but not its state: " + e.what());
            }
        }
    });
}

size_t Service::session_count() const {
    const std::scoped_lock reg(registry_mutex_);
    return sessions_.size();
}

// ---- helpers ----------------------------------------------------------------------------------

Service::SessionPtr Service::find(const std::string & id) const {
    const std::scoped_lock reg(registry_mutex_);
    const auto it = sessions_.find(id);
    return it == sessions_.end() ? nullptr : it->second;
}

void Service::not_found(const std::string & id) {
    throw ApiError(404, "session_not_found", "there is no session " + id);
}

void Service::precondition_required() {
    throw ApiError(428, "precondition_required", "send the session's etag in the body (\"etag\") or in the If-Match header");
}

void Service::precondition_failed(bool disagree) {
    const std::string how = disagree ? "the etag in the body and the one in the If-Match header disagree, and at least one of them"
                                     : "the etag";
    throw ApiError(412, "precondition_failed",
                   how + " does not match the session's current etag. The session was not changed. Read the session to see its "
                         "messages and its etag.");
}

size_t Service::resident_count() const {
    size_t n = 0;
    const std::scoped_lock reg(registry_mutex_);
    for (const auto & [id, s] : sessions_) {
        n += s->ctx != 0;
    }
    return n;
}

// Engine thread (the only writer of `ctx`): the sessions that hold a context, with what a client needs
// to choose which one to park or delete.
Json Service::residents_json() const {
    const auto now = std::chrono::steady_clock::now();
    Json out = Json::array();
    const std::scoped_lock reg(registry_mutex_);
    for (const auto & [id, s] : sessions_) {
        if (!s->ctx) {
            continue;
        }
        const double idle = std::chrono::duration<double>(now - s->last_used).count();
        out.push_back(Json{{"id", id},
                            {"tier", name(s->tier())},
                            {"kv_tokens", s->data.held},
                            {"context_tokens", s->data.context_tokens},
                            {"idle_seconds", std::round(idle * 10.0) / 10.0},
                            {"busy", s->busy}});
    }
    return out;
}

void Service::vram_full(bool limit) {
    const std::string how = limit
        ? "at most " + std::to_string(cfg_.max_resident) + " session(s) may hold a context in VRAM (--max-resident), and the sessions in details do. "
        : "not enough VRAM for the context. ";
    throw ApiError(409, "vram_full",
                   how + "Nothing is evicted on behalf of a request: move a resident session out of vram (PATCH tier memory or disk), "
                         "or delete one, and try again. A session that is busy frees its slot when its turn ends.")
        .records(residents_json())
        .retry_after(kCapacityRetrySeconds);
}

void Service::require_resident_slot() {
    if (cfg_.max_resident > 0 && resident_count() >= cfg_.max_resident) {
        vram_full(true);
    }
}

void Service::session_busy(const std::string & id) {
    throw ApiError(409, "session_busy", "session " + id + " has a generation in progress; wait for it or cancel it")
        .retry_after(kCapacityRetrySeconds);
}

Json Service::resource(const Session & s) const {
    Json history = Json::array();
    for (const Json & entry : s.data.history) {
        history.push_back(entry);
    }
    Json checkpoints = Json::array();
    for (const Session::Checkpoint & c : s.checkpoints) {
        checkpoints.push_back(Json{{"kv_tokens", c.held}, {"bytes", c.bytes}, {"pinned", c.pinned}, {"compaction", c.compaction},
                                    {"stored", c.on_disk ? (c.snapshot ? "ram+disk" : "disk") : "ram"}});
    }
    return Json{{"id", s.data.id},
                 {"etag", s.data.etag},
                 {"tier", name(s.tier())},
                 {"n_messages", s.data.messages.size()},
                 {"n_tokens", s.data.tokens.size()},
                 {"kv_tokens", s.data.held},
                 {"context_tokens", s.data.context_tokens},
                 {"updated_at", s.data.updated_at},
                 {"created_at", s.data.created_at},
                 {"messages", messages_json(s.data.messages)},
                 {"usage", s.data.usage.to_json()},
                 {"state", s.data.state ? s.data.state->to_json() : Json(nullptr)},
                 {"busy", s.busy},
                 {"last_stop_reason", s.data.last_stop_reason.empty() ? Json(nullptr) : Json(s.data.last_stop_reason)},
                 {"checkpoints", checkpoints},
                 {"history", history}};
}

std::vector<Token> Service::session_tokens(const std::string & id) {
    const SessionPtr s = find(id);
    if (!s) {
        not_found(id);
    }
    const std::shared_lock lk(s->mutex);
    return s->data.tokens;
}

Json Service::summary(const Session & s) const {
    return Json{{"id", s.data.id},
                 {"etag", s.data.etag},
                 {"tier", name(s.tier())},
                 {"n_messages", s.data.messages.size()},
                 {"n_tokens", s.data.tokens.size()},
                 {"kv_tokens", s.data.held},
                 {"context_tokens", s.data.context_tokens},
                 {"updated_at", s.data.updated_at},
                 {"busy", s.busy}};
}

void Service::persist(Session & s) {
    s.data.tier = s.tier();
    sync_snapshot_refs(s, s.data);
    store_.write_meta(s.data);
}

void Service::record(Session & s, const std::string & event, Tier from, const std::string & detail) {
    Json entry{{"at", now_rfc3339()}, {"event", event}, {"from", name(from)}, {"to", name(s.tier())},
               {"kv_tokens", s.data.held}, {"context_tokens", s.data.context_tokens}};
    if (!detail.empty()) {
        entry["detail"] = detail;
    }
    s.data.history.push_back(std::move(entry));
    if (s.data.history.size() > kHistoryEntries) {
        s.data.history.erase(s.data.history.begin(), s.data.history.end() - std::ptrdiff_t(kHistoryEntries));
    }
    log_line("session " + s.data.id + " event=" + event + " from=" + name(from) + " to=" + name(s.tier()) + " kv_tokens=" +
             std::to_string(s.data.held) + " context_tokens=" + std::to_string(s.data.context_tokens) + (detail.empty() ? "" : " detail=\"" + detail + "\""));
}

uint64_t Service::ram_bytes() const {
    uint64_t total = 0;
    const std::scoped_lock reg(registry_mutex_);
    for (const auto & [id, s] : sessions_) {
        total += s->blob.size();
    }
    return total;
}

uint64_t Service::disk_bytes() const {
    uint64_t total = 0;
    const std::scoped_lock reg(registry_mutex_);
    for (const auto & [id, s] : sessions_) {
        total += s->on_disk && s->data.state ? s->data.state->bytes : 0;
    }
    return total + prefix_->disk_bytes();
}

// ---- create, read, delete -----------------------------------------------------------------------

Json Service::create_session(const CreateSessionRequest & request) {
    return thread_.run([&] {
        auto s = std::make_shared<Session>();
        s->data.id = random_id();
        s->data.created_at = s->data.updated_at = now_rfc3339();
        s->data.context_tokens = request.context_tokens;
        const EtagStream fresh;
        s->data.hash_state = fresh.state();
        s->data.etag = fresh.etag();
        s->data.tier = Tier::vram;   // nothing to hold yet: the first continuation creates the context
        s->data.engine = engine_.tag();
        record(*s, "created", Tier::none);
        store_.create_session(s->data.id);
        store_.write_meta(s->data);
        const std::scoped_lock reg(registry_mutex_);
        sessions_[s->data.id] = s;
        return resource(*s);
    });
}

Json Service::list_sessions() {
    std::vector<SessionPtr> all;
    {
        const std::scoped_lock reg(registry_mutex_);
        for (const auto & [id, s] : sessions_) {
            all.push_back(s);
        }
    }
    Json out = Json::array();
    size_t residents = 0;
    for (const SessionPtr & s : all) {
        const std::shared_lock lk(s->mutex);
        residents += s->ctx != 0;
        out.push_back(summary(*s));
    }
    return Json{{"sessions", out}, {"max_resident", cfg_.max_resident}, {"residents", residents}};
}

Json Service::get_session(const std::string & id) {
    const SessionPtr s = find(id);
    if (!s) {
        not_found(id);
    }
    const std::shared_lock lk(s->mutex);
    return resource(*s);
}

void Service::erase_session(const SessionPtr & s) {
    const std::string id = s->data.id;
    {
        const std::scoped_lock reg(registry_mutex_);
        sessions_.erase(id);
    }
    {
        const std::unique_lock lk(s->mutex);
        discard_context(*s);
        s->blob.clear();
        s->blob.shrink_to_fit();
    }
    store_.remove_session(id);
}

std::vector<std::string> Service::sweep_empty_sessions() {
    return thread_.run([&] {
        std::vector<std::string> removed;
        if (cfg_.empty_session_ttl_s <= 0) {
            return removed;
        }
        const double threshold = std::max(cfg_.empty_session_ttl_s, cfg_.empty_session_min_age_s);
        const auto now = std::chrono::steady_clock::now();
        std::vector<SessionPtr> candidates;
        {
            const std::scoped_lock reg(registry_mutex_);
            for (const auto & [id, s] : sessions_) {
                const bool empty = s->data.messages.empty() && s->data.tokens.empty() && !s->data.state && !s->on_disk && s->blob.empty();
                if (empty && !s->busy && std::chrono::duration<double>(now - s->last_used).count() >= threshold) {
                    candidates.push_back(s);
                }
            }
        }
        for (const SessionPtr & s : candidates) {
            const bool wanted = std::any_of(waiting_.begin(), waiting_.end(), [&](const WorkPtr & w) { return w->turn->request().session == s->data.id; });
            if (wanted) {
                continue;
            }
            const double idle = std::chrono::duration<double>(now - s->last_used).count();
            const bool resident = s->ctx != 0;
            erase_session(s);
            log_line("info: session " + s->data.id + " event=expired reason=empty idle_seconds=" + std::to_string(int(idle)) + " context_tokens=" +
                     std::to_string(s->data.context_tokens) + " resident=" + (resident ? "yes" : "no") +
                     " (no messages and no state for --empty-session-ttl-seconds)");
            removed.push_back(s->data.id);
        }
        return removed;
    });
}

void Service::sweeper_loop() {
    const double period_s = std::clamp(cfg_.empty_session_ttl_s / 4.0, 0.05, 5.0);
    std::unique_lock lk(sweeper_mutex_);
    while (!sweeper_stop_) {
        sweeper_cv_.wait_for(lk, std::chrono::duration<double>(period_s), [this] { return sweeper_stop_; });
        if (sweeper_stop_) {
            break;
        }
        lk.unlock();
        try {
            sweep_empty_sessions();
        } catch (const std::exception & e) {
            log_line(std::string("sweep of empty sessions failed: ") + e.what());
        }
        lk.lock();
    }
}

void Service::stop_sweeper() {
    {
        const std::scoped_lock lk(sweeper_mutex_);
        sweeper_stop_ = true;
    }
    sweeper_cv_.notify_all();
    if (sweeper_.joinable()) {
        sweeper_.join();
    }
}

void Service::delete_session(const std::string & id) {
    for (;;) {
        // a turn of the session is cancelled first; the session is deleted when it has ended
        const TurnPtr running = thread_.run([&]() -> TurnPtr {
            const SessionPtr s = find(id);
            if (!s) {
                not_found(id);
            }
            if (!s->busy) {
                erase_session(s);
                log_line("session " + id + " event=deleted");
                return nullptr;
            }
            for (const WorkPtr & w : active_) {
                if (w->s == s) {
                    return w->turn;
                }
            }
            throw std::logic_error("session " + id + " is busy without a turn");
        });
        if (!running) {
            return;
        }
        running->cancel();
        thread_.wake();
        std::vector<Token> ignored;
        while (!running->wait_tokens(SIZE_MAX, std::chrono::milliseconds(100), ignored)) {
        }
    }
}

Json Service::cancel_turns(const std::string & id) {
    const std::vector<TurnPtr> turns = thread_.run([&] {
        if (!find(id)) {
            not_found(id);
        }
        std::vector<TurnPtr> found;
        for (const WorkPtr & w : active_) {
            if (w->turn->request().session == id) {
                found.push_back(w->turn);
            }
        }
        for (const WorkPtr & w : waiting_) {
            if (w->turn->request().session == id) {
                found.push_back(w->turn);
            }
        }
        if (found.empty()) {
            throw ApiError(409, "not_generating", "session " + id + " has no generation in progress and none waiting; nothing was cancelled");
        }
        return found;
    });
    for (const TurnPtr & turn : turns) {
        turn->cancel();
    }
    thread_.wake();
    for (const TurnPtr & turn : turns) {
        std::vector<Token> ignored;
        while (!turn->wait_tokens(SIZE_MAX, std::chrono::milliseconds(100), ignored)) {
            thread_.wake();
        }
    }
    return get_session(id);
}

// ---- tiers --------------------------------------------------------------------------------------

ContextId Service::create_context(uint32_t n_ctx) {
    try {
        return engine_.create_context(n_ctx);
    } catch (const EngineException & e) {
        if (e.error != EngineError::no_memory) {
            throw;
        }
    }
    vram_full(false);
}

void Service::discard_context(Session & s) {
    if (s.ctx) {
        engine_.free_context(s.ctx);
        s.ctx = 0;
    }
}

void Service::ensure_blob(Session & s) {
    if (!s.blob.empty()) {
        return;
    }
    if (s.ctx) {
        s.blob = engine_.save_state(s.ctx);
        s.data.state = describe_state(s.blob);
        return;
    }
    if (!s.on_disk) {
        throw std::logic_error("session " + s.data.id + " has no state to park");
    }
    const std::vector<uint8_t> blob = store_.read_state(s.data.id);
    if (describe_state(blob) != s.data.state) {
        const Tier before = s.tier();
        drop_copies(s);
        counters_.states_lost++;
        record(s, "state_lost", before, "state.bin does not match its record");
        persist(s);
        throw ApiError(409, "state_lost", "state.bin of session " + s.data.id + " does not match its record; the state was dropped");
    }
    s.blob = blob;
}

void Service::ensure_on_disk(Session & s) {
    write_checkpoints(s);
    if (s.on_disk) {
        return;
    }
    if (s.blob.empty()) {
        ensure_blob(s);
    }
    store_.write_state(s.data.id, s.blob);
    s.data.state = describe_state(s.blob);
    s.on_disk = true;
}

void Service::drop_copies(Session & s) {
    s.blob.clear();
    s.blob.shrink_to_fit();
    if (s.on_disk) {
        store_.remove_state(s.data.id);
        s.on_disk = false;
    }
    s.data.state.reset();
}

// Loads a serialized state into `ctx` and verifies it against the record at every step.
bool Service::restore_into(ContextId ctx, const std::vector<uint8_t> & state, size_t n_tokens,
                           const std::optional<StateRef> & record, std::string & why) {
    if (record && describe_state(state) != *record) {
        why = "size or SHA-256 differs from the record";
        return false;
    }
    if (!engine_.state_matches(state, n_tokens, why)) {
        return false;
    }
    if (!engine_.load_state(ctx, state, why)) {
        return false;
    }
    if (!engine_.context_holds(ctx, n_tokens)) {
        why = "after loading, the sequence does not hold " + std::to_string(n_tokens) + " tokens";
        return false;
    }
    return true;
}

// vram: a live context that holds the session's tokens. A parked state is loaded when there is one
// and moves are allowed, otherwise the tokens are prefetched again. Returns which of the two.
std::string Service::promote(Session & s) {
    require_resident_slot();
    const ContextId ctx = create_context(s.data.context_tokens);
    CtxGuard guard{engine_, ctx};
    bool restored = false;
    const bool parked = !s.blob.empty() || s.on_disk;
    if (cfg_.state_moves && parked && !s.data.tokens.empty()) {
        std::string why;
        const std::vector<uint8_t> state = s.on_disk ? store_.read_state(s.data.id) : s.blob;
        restored = restore_into(ctx, state, s.data.held, s.data.state, why);
        if (restored) {
            // A copy on disk is kept until the tokens change: it saves a re-prefill after a crash.
            s.blob.clear();
            s.blob.shrink_to_fit();
        } else {
            log_line("session " + s.data.id + ": the parked state does not validate (" + why + "); the tokens are prefetched again");
            drop_copies(s);
        }
    }
    if (!restored) {
        // exactly what the record says the state covers: tokens[held..] are fed by the next continuation
        const std::vector<Token> covered(s.data.tokens.begin(), s.data.tokens.begin() + std::ptrdiff_t(s.data.held));
        engine_.prefill(ctx, covered);
        forget_all_checkpoints(s);   // they were taken over cells that this context did not compute
    }
    discard_context(s);
    s.ctx = ctx;
    guard.keep = true;
    return restored ? "state loaded" : "rebuilt from the tokens";
}

// Fills a new context with what the record says the session holds: the saved state when there is one
// and states may move, else the tokens processed again. Returns false when the state did not validate
// and the tokens were used.
bool Service::refill_context(Session & s, ContextId ctx, const std::vector<uint8_t> & state) {
    if (s.data.held == 0) {
        return true;
    }
    if (cfg_.state_moves && !state.empty()) {
        std::string why;
        if (restore_into(ctx, state, s.data.held, std::nullopt, why)) {
            return true;
        }
        log_line("session " + s.data.id + ": the state copied into the new context does not validate (" + why +
                 "); the tokens are prefetched again");
        engine_.clear(ctx);
    }
    const std::vector<Token> covered(s.data.tokens.begin(), s.data.tokens.begin() + std::ptrdiff_t(s.data.held));
    engine_.prefill(ctx, covered);
    forget_all_checkpoints(s);
    return false;
}

// The capacity of the session's context. A parked session only changes its record. A live one gets a
// new context that receives its state. The old context is freed before the new one is created, so the
// peak is the larger of the two, not their sum (one resident session may use nearly all the VRAM). The
// state waits in host RAM meanwhile. When the new context does not fit, the old capacity is created
// again and filled from the same state, and the request fails with the session as it was.
void Service::resize(Session & s, uint32_t context_tokens) {
    if (context_tokens < s.data.tokens.size() + engine_.closing_headroom()) {
        throw ApiError(409, "context_too_small",
                       "the session holds " + std::to_string(s.data.tokens.size()) + " tokens; a context of " + std::to_string(context_tokens) +
                           " cannot hold them and the end-of-turn marker");
    }
    if (engine_.capacity_for(context_tokens) < context_tokens) {
        throw ApiError(409, "context_fixed",
                       "this server gives every session a context of " + std::to_string(engine_.capacity_for(context_tokens)) +
                           " tokens (--slot-context-tokens); it cannot be larger");
    }
    if (s.ctx && engine_.context_capacity(s.ctx) != engine_.capacity_for(context_tokens)) {
        const std::vector<uint8_t> state = cfg_.state_moves && s.data.held > 0 ? engine_.save_state(s.ctx) : std::vector<uint8_t>{};
        const uint32_t old_context_tokens = s.data.context_tokens;
        discard_context(s);
        ContextId fresh = 0;
        try {
            fresh = create_context(context_tokens);
        } catch (...) {
            const std::exception_ptr refusal = std::current_exception();
            try {
                const ContextId back = create_context(old_context_tokens);
                CtxGuard guard{engine_, back};
                refill_context(s, back, state);
                s.ctx = back;
                guard.keep = true;
            } catch (const std::exception & e) {
                // the old capacity did not come back either: the state is kept in RAM, the session is parked
                log_line("session " + s.data.id + ": the old context could not be created again (" + e.what() + "); the state is parked in memory");
                if (!state.empty()) {
                    s.blob = state;
                    s.data.state = describe_state(state);
                }
            }
            std::rethrow_exception(refusal);
        }
        CtxGuard guard{engine_, fresh};
        refill_context(s, fresh, state);
        s.ctx = fresh;
        guard.keep = true;
    }
    s.data.context_tokens = context_tokens;
}

Json Service::patch_session(const std::string & id, const PatchSessionRequest & request) {
    return thread_.run([&] {
        const SessionPtr s = find(id);
        if (!s) {
            not_found(id);
        }
        if (s->busy) {
            session_busy(id);
        }
        const std::unique_lock lk(s->mutex);
        s->last_used = std::chrono::steady_clock::now();
        if (request.context_tokens && *request.context_tokens != s->data.context_tokens) {
            const Tier before = s->tier();
            const uint32_t old = s->data.context_tokens;
            resize(*s, *request.context_tokens);
            record(*s, "resized", before, std::to_string(old) + " -> " + std::to_string(*request.context_tokens));
            persist(*s);
        }
        // Nothing was ever fed to a context: there is no state, so there is nothing to park or to build.
        if (request.tier && !s->data.tokens.empty() && s->tier() != *request.tier) {
            const Tier before = s->tier();
            std::string detail;
            switch (*request.tier) {
                case Tier::vram:
                    detail = promote(*s);
                    break;
                case Tier::memory: {
                    const uint64_t in_ram = ram_bytes();
                    ensure_blob(*s);
                    if (cfg_.memory_budget > 0 && in_ram + s->blob.size() > cfg_.memory_budget) {
                        const uint64_t bytes = s->blob.size();
                        if (before != Tier::memory) {
                            s->blob.clear();
                            s->blob.shrink_to_fit();
                            if (!s->on_disk) {
                                s->data.state.reset();
                            }
                        }
                        throw ApiError(409, "memory_full",
                                       "the state of " + std::to_string(bytes) + " bytes does not fit into the RAM budget (" +
                                           std::to_string(in_ram) + " of " + std::to_string(cfg_.memory_budget) +
                                           " bytes in use). Nothing was changed: move a session to disk, or delete one.")
                            .retry_after(kCapacityRetrySeconds);
                    }
                    discard_context(*s);
                    break;
                }
                case Tier::disk: {
                    const uint64_t on_disk = disk_bytes();
                    const bool had_blob = !s->blob.empty();
                    if (!s->on_disk) {
                        ensure_blob(*s);
                        if (cfg_.disk_budget > 0 && on_disk + s->blob.size() > cfg_.disk_budget) {
                            const uint64_t bytes = s->blob.size();
                            if (!had_blob) {
                                s->blob.clear();
                                s->blob.shrink_to_fit();
                                s->data.state.reset();
                            }
                            throw ApiError(409, "disk_full",
                                           "the state of " + std::to_string(bytes) + " bytes does not fit into the disk budget (" +
                                               std::to_string(on_disk) + " of " + std::to_string(cfg_.disk_budget) +
                                               " bytes in use). Nothing was changed: delete a session.")
                                .retry_after(kCapacityRetrySeconds);
                        }
                    }
                    ensure_on_disk(*s);
                    discard_context(*s);
                    s->blob.clear();
                    s->blob.shrink_to_fit();
                    break;
                }
                case Tier::none:
                    break;
            }
            record(*s, "moved", before, detail);
            persist(*s);
        }
        return resource(*s);
    });
}

// ---- statistics -----------------------------------------------------------------------------------

Json Service::prefix_cache_status() {
    return thread_.run([&] { return prefix_->to_json(); });
}

size_t Service::prefix_cache_clear() {
    return thread_.run([&] { return prefix_->clear(); });
}

void Service::prefix_cache_remove(const std::string & id) {
    thread_.run([&] {
        if (!prefix_->erase(id)) {
            throw ApiError(404, "prefix_not_found", "there is no prefix cache entry " + id);
        }
    });
}

Json Service::stats() {
    return thread_.run([&] {
        std::map<std::string, size_t> tiers{{"vram", 0}, {"memory", 0}, {"disk", 0}, {"none", 0}};
        uint64_t vram = 0;
        size_t busy = 0;
        Json resident_ids = Json::array();
        {
            const std::scoped_lock reg(registry_mutex_);
            for (const auto & [id, s] : sessions_) {
                if (s->ctx) {
                    resident_ids.push_back(id);
                }
                tiers[name(s->tier())]++;
                vram += s->ctx ? engine_.context_bytes(s->ctx) : 0;
                busy += s->busy;
            }
        }
        const MemoryPicture pic = engine_.memory_picture();
        const Counters & c = counters_;
        const auto rate = [](double n, double seconds) { return seconds > 0 ? std::round(n / seconds * 10.0) / 10.0 : 0.0; };
        return Json{
            {"model", model_tag_},
            {"sessions", Json{{"total", session_count()}, {"busy", busy}, {"by_tier", tiers}, {"max_resident", cfg_.max_resident},
                               {"residents", resident_ids.size()}, {"resident_sessions", resident_ids}}},
            {"turns", Json{{"active", active_.size()}, {"queued", waiting_.size()}, {"completed", c.turns}, {"failed", c.failed},
                            {"cancelled", c.cancelled}, {"queue_rejections", c.queue_rejections}, {"queue_timeouts", c.queue_timeouts}}},
            {"limits", Json{{"max_active", cfg_.max_active}, {"max_resident", cfg_.max_resident},
                             {"empty_session_ttl_seconds", cfg_.empty_session_ttl_s}, {"max_queue", cfg_.max_queue}, {"memory_budget_bytes", cfg_.memory_budget},
                             {"disk_budget_bytes", cfg_.disk_budget}, {"checkpoint_budget_bytes", cfg_.checkpoint_budget}, {"checkpoints_per_session", cfg_.checkpoints_per_session},
                             {"max_context_tokens", cfg_.limits.max_context_tokens},
                             {"batching", engine_.batches()}, {"canonical_state", cfg_.canonical_state}}},
            {"state_source", Json{{"reused", c.reused}, {"moved", c.moved}, {"reprefilled", c.reprefilled}}},
            {"tokens", Json{{"prompt", c.prompt_tokens}, {"cached", c.cached_tokens}, {"prefilled", c.prefill_tokens},
                             {"completion", c.completion_tokens},
                             {"cache_hit_rate", c.prompt_tokens ? std::round(double(c.cached_tokens) / double(c.prompt_tokens) * 1000.0) / 1000.0 : 0.0}}},
            {"throughput", Json{{"prefill_tokens_per_second", rate(double(c.prefill_tokens), c.prefill_s)},
                                 {"decode_tokens_per_second_per_stream", rate(double(c.completion_tokens), c.decode_s)},
                                 {"decode_tokens_per_second_engine", rate(double(c.completion_tokens), c.decode_wall_s)},
                                 {"evaluations", c.evaluations}}},
            {"memory", Json{{"vram_contexts_bytes", vram}, {"vram_free_bytes", pic.available}, {"vram_total_bytes", pic.total},
                             {"ram_states_bytes", ram_bytes()}, {"disk_states_bytes", disk_bytes() - prefix_->disk_bytes()},
                             {"checkpoints_bytes", checkpoint_bytes()}, {"checkpoints_disk_bytes", checkpoint_disk_bytes()},
                             {"prefix_cache_ram_bytes", prefix_->ram_bytes()}, {"prefix_cache_disk_bytes", prefix_->disk_bytes()}}},
            {"prefix_cache", Json{{"enabled", prefix_->enabled()}, {"entries", prefix_->size()}, {"hits", prefix_->hits},
                                   {"partial_hits", prefix_->partial_hits}, {"misses", prefix_->misses}, {"created", prefix_->created},
                                   {"evicted", prefix_->evicted}, {"tokens_saved", prefix_->tokens_saved}}},
            {"states_lost", c.states_lost}};
    });
}

}   // namespace kv

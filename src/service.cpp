#include "service.h"

#include <algorithm>

namespace kv {

namespace {

Json messages_json(const std::vector<Json> & messages) {
    Json out = Json::array();
    for (const Json & m : messages) {
        out.push_back(m);
    }
    return out;
}

}   // namespace

Service::Service(Engine & engine, Store & store, ServiceConfig config) : engine_(engine), store_(store), cfg_(std::move(config)) {}

// ---- lifecycle --------------------------------------------------------------------------------

void Service::open() {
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
        bool usable = s->data.engine == engine_.tag() && s->data.tokens.size() <= s->data.context_tokens;
        if (!usable) {
            log_line("session " + id + ": its tokens and state were not made by this engine; they are rebuilt when needed");
            s->data.tokens.clear();
            s->data.held = 0;
            s->data.state.reset();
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
        // A state.bin without a record describing it belongs to an earlier turn of the session.
        if (!s->on_disk && file_exists(state_file)) {
            store_.remove_state(id);
        }
        const Tier live_tier = s->tier();
        const bool changed = s->data.tier != live_tier || !usable || (had_state && !s->data.state);
        s->data.tier = live_tier;
        if (changed) {
            store_.write_meta(s->data);
        }
        const std::scoped_lock reg(registry_mutex_);
        sessions_[id] = std::move(s);
    }
}

void Service::shutdown() {
    const std::scoped_lock op(engine_mutex_);
    std::vector<SessionPtr> all;
    {
        const std::scoped_lock reg(registry_mutex_);
        for (const auto & [id, s] : sessions_) {
            all.push_back(s);
        }
    }
    for (const SessionPtr & s : all) {
        try {
            const std::unique_lock lk(s->mutex);
            if (s->ctx || !s->blob.empty()) {
                ensure_on_disk(*s);
            }
            discard_context(*s);
            s->blob.clear();
            s->blob.shrink_to_fit();
            persist(*s);
        } catch (const std::exception & e) {
            log_line("shutdown: session " + s->data.id + " keeps its record but not its state: " + e.what());
        }
    }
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
                   how + " does not match the session's current etag. The session was not changed. There is no repair path: "
                         "delete the session and create a new one.");
}

void Service::vram_full() const {
    throw ApiError(409, "vram_full",
                   std::string("not enough VRAM for the context") +
                       (cfg_.evict == EvictPolicy::never ? " and eviction is disabled (--evict never)" : ", even after evicting every other live session") +
                       ".");
}

Json Service::resource(const Session & s) const {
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
                 {"state", s.data.state ? s.data.state->to_json() : Json(nullptr)}};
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
                 {"context_tokens", s.data.context_tokens},
                 {"updated_at", s.data.updated_at}};
}

void Service::persist(Session & s) {
    s.data.tier = s.tier();
    store_.write_meta(s.data);
}

// ---- create, read, delete -----------------------------------------------------------------------

Json Service::create_session(const CreateSessionRequest & request) {
    const std::scoped_lock op(engine_mutex_);
    auto s = std::make_shared<Session>();
    s->data.id = random_id();
    s->data.created_at = s->data.updated_at = now_rfc3339();
    s->data.context_tokens = request.context_tokens;
    const EtagStream fresh;
    s->data.hash_state = fresh.state();
    s->data.etag = fresh.etag();
    s->data.tier = Tier::vram;   // nothing to hold yet: the first continuation creates the context
    s->data.engine = engine_.tag();
    touch(*s);
    store_.create_session(s->data.id);
    store_.write_meta(s->data);
    const std::scoped_lock reg(registry_mutex_);
    sessions_[s->data.id] = s;
    return resource(*s);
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
    for (const SessionPtr & s : all) {
        const std::shared_lock lk(s->mutex);
        out.push_back(summary(*s));
    }
    return Json{{"sessions", out}};
}

Json Service::get_session(const std::string & id) {
    const SessionPtr s = find(id);
    if (!s) {
        not_found(id);
    }
    const std::shared_lock lk(s->mutex);
    return resource(*s);
}

void Service::delete_session(const std::string & id) {
    const std::scoped_lock op(engine_mutex_);
    const SessionPtr s = find(id);
    if (!s) {
        not_found(id);
    }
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

// ---- tiers --------------------------------------------------------------------------------------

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
        drop_copies(s);
        throw ApiError(409, "state_lost", "state.bin of session " + s.data.id + " does not match its record; the state was dropped");
    }
    s.blob = blob;
}

void Service::ensure_on_disk(Session & s) {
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
// and moves are allowed, otherwise the tokens are prefetched again.
void Service::promote(Session & s, std::vector<std::string> & evicted) {
    const ContextId ctx = make_room_and_create(s.data.context_tokens, &s, evicted);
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
    }
    discard_context(s);
    s.ctx = ctx;
    guard.keep = true;
}

Json Service::patch_session(const std::string & id, Tier target) {
    const std::scoped_lock op(engine_mutex_);
    const SessionPtr s = find(id);
    if (!s) {
        not_found(id);
    }
    std::vector<std::string> evicted;
    {
        const std::unique_lock lk(s->mutex);
        // Nothing was ever fed to a context: there is no state, so there is nothing to park or to build.
        if (!s->data.tokens.empty() && s->tier() != target) {
            switch (target) {
                case Tier::vram:
                    promote(*s, evicted);
                    break;
                case Tier::memory:
                    ensure_blob(*s);
                    discard_context(*s);
                    break;
                case Tier::disk:
                    ensure_on_disk(*s);
                    discard_context(*s);
                    s->blob.clear();
                    s->blob.shrink_to_fit();
                    break;
                case Tier::none:
                    break;
            }
            touch(*s);
            persist(*s);
        }
    }
    Json out = resource(*s);
    if (!evicted.empty()) {
        Json list = Json::array();
        for (const std::string & e : evicted) {
            list.push_back(e);
        }
        out["evicted"] = list;
    }
    return out;
}

// ---- VRAM planning ------------------------------------------------------------------------------

std::vector<Service::SessionPtr> Service::evictable(const Session * keep) const {
    std::vector<std::pair<uint64_t, SessionPtr>> found;
    {
        const std::scoped_lock reg(registry_mutex_);
        for (const auto & [id, s] : sessions_) {
            if (s.get() == keep) {
                continue;
            }
            const std::shared_lock lk(s->mutex);
            if (s->ctx) {
                found.emplace_back(s->last_used, s);
            }
        }
    }
    std::sort(found.begin(), found.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    std::vector<SessionPtr> out;
    for (auto & [stamp, s] : found) {
        out.push_back(std::move(s));
    }
    return out;
}

// vram -> memory: the state is kept, only the GPU context is given up.
void Service::evict(Session & s, std::vector<std::string> & evicted) {
    const std::unique_lock lk(s.mutex);
    ensure_blob(s);
    discard_context(s);
    touch(s);
    persist(s);
    evicted.push_back(s.data.id);
    log_line("evicted session " + s.data.id + " to memory");
}

// Creates a context of `n_ctx` tokens, demoting the least recently used sessions until it fits.
// Throws vram_full (409) without changing anything when the context cannot fit even then.
ContextId Service::make_room_and_create(uint32_t n_ctx, const Session * keep, std::vector<std::string> & evicted) {
    for (;;) {
        try {
            return engine_.create_context(n_ctx);
        } catch (const EngineException & e) {
            if (e.error != EngineError::no_memory) {
                throw;
            }
        }
        if (cfg_.evict == EvictPolicy::never) {
            vram_full();
        }
        const std::vector<SessionPtr> candidates = evictable(keep);
        MemoryPicture pic = engine_.memory_picture();
        if (pic.known) {
            const size_t need = pic.fixed + pic.per_token * n_ctx;
            if (pic.available + live_bytes(candidates) < need) {
                vram_full();   // not evicting anything: it would not help
            }
            for (const SessionPtr & c : candidates) {
                if (pic.available >= need) {
                    break;
                }
                evict(*c, evicted);
                pic = engine_.memory_picture();
            }
        } else {
            if (candidates.empty()) {
                vram_full();
            }
            evict(*candidates.front(), evicted);
        }
    }
}

// Frees the session's own context so that a bigger one can take its place. The parked copy, if any,
// stays. Throws vram_full without changing anything when the bigger context cannot fit afterwards.
void Service::free_with_room(Session & s, uint32_t n_ctx, std::vector<std::string> & evicted) {
    MemoryPicture pic = engine_.memory_picture();
    if (pic.known) {
        const size_t need = pic.fixed + pic.per_token * n_ctx;
        const size_t own = engine_.context_bytes(s.ctx);
        const std::vector<SessionPtr> candidates = evictable(&s);
        const size_t others = live_bytes(candidates);
        if (pic.available + own + (cfg_.evict == EvictPolicy::never ? 0 : others) < need) {
            vram_full();
        }
        for (const SessionPtr & c : candidates) {
            if (pic.available + own >= need) {
                break;
            }
            evict(*c, evicted);
            pic = engine_.memory_picture();
        }
    }
    // Without a cost estimate nothing is evicted here; make_room_and_create() then evicts one session
    // at a time, each time only because the creation failed for lack of memory.
    discard_context(s);
}

// ---- VRAM accounting ---------------------------------------------------------------------------

size_t Service::live_bytes(const std::vector<SessionPtr> & sessions) const {
    size_t total = 0;
    for (const SessionPtr & s : sessions) {
        const std::shared_lock lk(s->mutex);
        total += engine_.context_bytes(s->ctx);
    }
    return total;
}

}   // namespace kv

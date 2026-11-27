// service_edit.cpp - the calls that change a conversation without generating: PUT messages (the
// conversation is replaced and the KV state is cut back to what the old and the new one share) and
// fork (a second session with a copy of the state). And the checkpoints that make the first one cheap.
//
// A state of this model cannot be cut back by dropping cells alone: its sliding-window cells and its
// recurrent part are overwritten as it advances. The way to a state of fewer tokens is the snapshot of
// that point (the window cells and the recurrent state, 164 MiB) plus dropping the full-attention
// cells after it, which never change once written. Those are the checkpoints: the snapshot at the
// start of every turn, the one after the system messages that open a conversation, the ones a client
// pins, and, with --checkpoint-interval, snapshots at regular distances while a prompt is processed.
// snapshot_policy.h says which are kept.
#include "service.h"

#include <algorithm>

#include "snapshot_policy.h"

namespace kv {

namespace {

size_t common_prefix(const std::vector<Token> & a, const std::vector<Token> & b) {
    return size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
}

}   // namespace

void Service::check_precondition(const Session & s, const std::optional<std::string> & etag,
                                 const std::optional<std::vector<ETag>> & if_match) const {
    const bool in_body = etag.has_value();
    const bool in_header = if_match.has_value();
    if (!in_body && !in_header) {
        precondition_required();
    }
    const bool body_ok = !in_body || *etag == s.data.etag;
    const bool header_ok = !in_header || if_match_satisfied(*if_match, s.data.etag);
    if (!body_ok || !header_ok) {
        precondition_failed(in_body && in_header && !if_match_satisfied(*if_match, *etag));
    }
}

void Service::not_resident(Tier tier) {
    throw ApiError(409, "not_resident",
                   std::string("the session's state is in tier \"") + name(tier) + "\", not in vram. This call never moves a state: " +
                       "send PATCH {\"tier\": \"vram\"} first. Nothing was changed.",
                   {Issue{"tier", name(tier), "the tier of the session"}});
}

// ---- checkpoints -------------------------------------------------------------------------------------

uint64_t Service::checkpoint_bytes() const {
    uint64_t total = 0;
    const std::scoped_lock reg(registry_mutex_);
    for (const auto & [id, s] : sessions_) {
        for (const Session::Checkpoint & c : s->checkpoints) {
            total += c.snapshot ? c.bytes : 0;
        }
    }
    return total;
}

uint64_t Service::checkpoint_disk_bytes() const {
    uint64_t total = 0;
    const std::scoped_lock reg(registry_mutex_);
    for (const auto & [id, s] : sessions_) {
        for (const Session::Checkpoint & c : s->checkpoints) {
            total += c.on_disk ? c.bytes : 0;
        }
    }
    return total;
}

std::vector<int> Service::checkpoint_classes(const Session & s, size_t head) const {
    std::vector<SnapshotPoint> points;
    for (const Session::Checkpoint & c : s.checkpoints) {
        points.push_back(SnapshotPoint{c.held, c.made, c.pinned, c.compaction});
    }
    for (const SnapshotPoint & p : points) {
        head = std::max(head, p.held);
    }
    return classify_snapshots(points, head, cfg_.checkpoints_per_session);
}

void Service::drop_checkpoint(Session & s, size_t index) {
    const Session::Checkpoint & c = s.checkpoints[index];
    if (c.on_disk) {
        store_.remove_snapshot(s.data.id, c.held);
    }
    s.checkpoints.erase(s.checkpoints.begin() + std::ptrdiff_t(index));
}

void Service::forget_all_checkpoints(Session & s) {
    while (!s.checkpoints.empty()) {
        drop_checkpoint(s, s.checkpoints.size() - 1);
    }
}

void Service::forget_checkpoints_after(Session & s, size_t held) {
    for (size_t i = s.checkpoints.size(); i-- > 0;) {
        if (s.checkpoints[i].held > held) {
            drop_checkpoint(s, i);
        }
    }
}

// The caller holds the unique lock of `s`.
void Service::thin_checkpoints(Session & s, size_t head) {
    const std::vector<int> classes = checkpoint_classes(s, head);
    for (size_t i = classes.size(); i-- > 0;) {
        if (classes[i] < 0) {
            drop_checkpoint(s, i);
        }
    }
}

// The caller holds the unique lock of `s`. A snapshot that is on disk gives up its RAM only; one that is
// not is dropped. The order: the thinned-out older ones, then the recent ones, then the compaction point,
// then the pinned ones and the newest of a session.
void Service::enforce_checkpoint_budget(Session & s) {
    if (cfg_.checkpoint_budget == 0) {
        return;
    }
    const uint64_t session_limit = cfg_.checkpoint_budget / 100 * std::min<uint32_t>(cfg_.checkpoint_session_share, 100);
    std::vector<SessionPtr> all;
    {
        const std::scoped_lock reg(registry_mutex_);
        for (const auto & [id, other] : sessions_) {
            all.push_back(other);
        }
    }
    const auto resident = [](const Session & x) {
        uint64_t total = 0;
        for (const Session::Checkpoint & c : x.checkpoints) {
            total += c.snapshot ? c.bytes : 0;
        }
        return total;
    };
    // the least valuable resident checkpoint of `x`: (class, made)
    struct Victim {
        Session * owner = nullptr;
        size_t index = 0;
        int cls = INT32_MAX;
        uint64_t made = UINT64_MAX;
    };
    const auto weakest = [&](Session & x) {
        Victim v;
        const std::vector<int> classes = checkpoint_classes(x, x.data.held);
        for (size_t i = 0; i < x.checkpoints.size(); i++) {
            if (x.checkpoints[i].snapshot && std::make_pair(classes[i], x.checkpoints[i].made) < std::make_pair(v.cls, v.made)) {
                v = Victim{&x, i, classes[i], x.checkpoints[i].made};
            }
        }
        return v;
    };
    const auto evict = [&](const Victim & v, const char * why) {
        Session::Checkpoint & c = v.owner->checkpoints[v.index];
        log_line("session " + v.owner->data.id + ": the snapshot of " + std::to_string(c.held) + " tokens leaves " +
                 (c.on_disk ? "RAM" : "the session") + " (" + why + ")");
        if (c.on_disk) {
            c.snapshot.reset();
        } else if (v.owner == &s) {
            drop_checkpoint(*v.owner, v.index);
        } else {
            const std::unique_lock lk(v.owner->mutex);
            drop_checkpoint(*v.owner, v.index);
        }
    };
    while (resident(s) > session_limit) {
        const Victim v = weakest(s);
        if (!v.owner) {
            break;
        }
        evict(v, "the share of one session");
    }
    for (;;) {
        uint64_t total = 0;
        Victim best;
        for (const SessionPtr & other : all) {
            total += resident(*other);
            const Victim v = weakest(*other);
            if (v.owner && std::make_pair(v.cls, v.made) < std::make_pair(best.cls, best.made)) {
                best = v;
            }
        }
        if (total <= cfg_.checkpoint_budget || !best.owner) {
            return;
        }
        evict(best, "the budget of all sessions");
    }
}

// The caller holds the unique lock of `s`. `head`: the boundary the context will hold when the caller is
// done (the policy measures distances from it).
void Service::add_checkpoint(Session & s, size_t held, std::shared_ptr<const Snapshot> snapshot, bool pinned, bool compaction) {
    const uint64_t session_limit = cfg_.checkpoint_budget / 100 * std::min<uint32_t>(cfg_.checkpoint_session_share, 100);
    if ((cfg_.checkpoints_per_session == 0 && !pinned) || cfg_.checkpoint_budget == 0 || held == 0 || !snapshot) {
        return;
    }
    const uint64_t bytes = snapshot->data.size();
    if (bytes > session_limit) {
        log_line("session " + s.data.id + ": no snapshot at " + std::to_string(held) + " tokens: its " + std::to_string(bytes >> 20) +
                 " MiB are more than the share of one session (" + std::to_string(session_limit >> 20) + " MiB)");
        return;
    }
    bool keep_pin = pinned;
    bool keep_compaction = compaction;
    for (size_t i = s.checkpoints.size(); i-- > 0;) {
        if (s.checkpoints[i].held == held) {
            keep_pin = keep_pin || s.checkpoints[i].pinned;
            keep_compaction = keep_compaction || s.checkpoints[i].compaction;
            drop_checkpoint(s, i);
        }
    }
    if (keep_compaction) {
        for (Session::Checkpoint & c : s.checkpoints) {
            c.compaction = false;
        }
    }
    Session::Checkpoint fresh;
    fresh.held = held;
    fresh.snapshot = std::move(snapshot);
    fresh.bytes = bytes;
    fresh.made = ++checkpoints_made_;
    fresh.pinned = keep_pin;
    fresh.compaction = keep_compaction;
    s.checkpoints.insert(std::upper_bound(s.checkpoints.begin(), s.checkpoints.end(), fresh,
                                          [](const Session::Checkpoint & a, const Session::Checkpoint & b) { return a.held < b.held; }),
                         std::move(fresh));
}

std::shared_ptr<const Snapshot> Service::checkpoint_snapshot(Session & s, size_t index) {
    Session::Checkpoint & c = s.checkpoints[index];
    if (c.snapshot) {
        return c.snapshot;
    }
    try {
        std::vector<uint8_t> data = store_.read_snapshot(s.data.id, c.held);
        if (data.size() == c.bytes && to_hex(sha256(data)) == c.sha256) {
            auto snap = std::make_shared<Snapshot>();
            snap->held = c.held;
            snap->data = std::move(data);
            c.snapshot = snap;
            return snap;
        }
        log_line("session " + s.data.id + ": the snapshot file of " + std::to_string(c.held) + " tokens does not match its record; it is dropped");
    } catch (const std::exception & e) {
        log_line("session " + s.data.id + ": the snapshot file of " + std::to_string(c.held) + " tokens cannot be read (" + e.what() + "); it is dropped");
    }
    drop_checkpoint(s, index);
    return nullptr;
}

// Writes the snapshots that are only in RAM, as far as the disk budget allows.
void Service::write_checkpoints(Session & s) {
    uint64_t on_disk = disk_bytes() + checkpoint_disk_bytes();
    for (Session::Checkpoint & c : s.checkpoints) {
        if (c.on_disk || !c.snapshot) {
            continue;
        }
        if (cfg_.disk_budget > 0 && on_disk + c.bytes > cfg_.disk_budget) {
            log_line("session " + s.data.id + ": the snapshot of " + std::to_string(c.held) + " tokens is not written (disk budget)");
            continue;
        }
        store_.write_snapshot(s.data.id, c.held, c.snapshot->data);
        c.sha256 = to_hex(sha256(c.snapshot->data));
        c.on_disk = true;
        on_disk += c.bytes;
    }
}

void Service::sync_snapshot_refs(Session & s, SessionData & data) const {
    data.snapshots.clear();
    for (const Session::Checkpoint & c : s.checkpoints) {
        if (c.on_disk) {
            data.snapshots.push_back(SnapshotRef{c.held, c.bytes, c.sha256, c.pinned, c.compaction});
        }
    }
}

// Puts the context back to the largest snapshot of at most `at_most` tokens (the cells after it are
// dropped) and forgets the snapshots after it, or empties the context. Returns the tokens the context
// holds afterwards. Does not touch the record.
size_t Service::rewind_context(Session & s, size_t at_most) {
    if (!s.ctx) {
        return 0;
    }
    for (size_t i = s.checkpoints.size(); i-- > 0;) {
        if (i >= s.checkpoints.size() || s.checkpoints[i].held > at_most) {
            continue;
        }
        const size_t held = s.checkpoints[i].held;
        const std::shared_ptr<const Snapshot> snap = cfg_.state_moves ? checkpoint_snapshot(s, i) : nullptr;
        if (!snap) {
            continue;
        }
        std::string why;
        if (engine_.rollback(s.ctx, *snap, why) && engine_.context_holds(s.ctx, held)) {
            forget_checkpoints_after(s, held);
            return held;
        }
        log_line("session " + s.data.id + ": the snapshot of " + std::to_string(held) + " tokens does not load (" + why + "); it is dropped");
        drop_checkpoint(s, i);
    }
    engine_.clear(s.ctx);
    forget_all_checkpoints(s);
    return 0;
}

// ---- PUT /sessions/{id}/messages ---------------------------------------------------------------------

Json Service::replace_messages(const std::string & id, const ReplaceMessagesRequest & request, const std::optional<std::vector<ETag>> & if_match) {
    return thread_.run([&] {
        const SessionPtr found = find(id);
        if (!found) {
            not_found(id);
        }
        if (found->busy) {
            session_busy(id);
        }
        Session & s = *found;
        const std::unique_lock lk(s.mutex);
        check_precondition(s, request.etag, if_match);
        if (s.tier() != Tier::vram) {
            not_resident(s.tier());
        }
        const SessionData & old = s.data;
        const PromptOptions options = request.options ? *request.options : options_from(old.options);
        const std::string key = engine_.prompt_key(options);
        const size_t n = request.messages.size();

        // The token stream of the new conversation. It is built on the stored stream as far as the two
        // conversations have the same messages (the stored tokens of a reply are the model's sampled ids,
        // which its text does not give back), and rendered from there.
        size_t same_messages = 0;
        while (same_messages < n && same_messages < old.messages.size() && old.messages[same_messages] == request.messages[same_messages].raw) {
            same_messages++;
        }
        SessionData::TurnEnd base;
        if (key == old.prompt_key) {
            for (const SessionData::TurnEnd & end : old.turn_ends) {
                if (end.n_messages > 0 && end.n_messages <= same_messages && end.n_tokens <= old.tokens.size()) {
                    base = end;
                }
            }
        }
        std::vector<Token> tokens;
        if (n > 0 && base.n_messages == n) {
            tokens.assign(old.tokens.begin(), old.tokens.begin() + std::ptrdiff_t(base.n_tokens));
        } else if (n > 0) {
            std::optional<Prompt> spliced;
            if (base.n_messages > 0) {
                const std::vector<Token> prefix(old.tokens.begin(), old.tokens.begin() + std::ptrdiff_t(base.n_tokens));
                spliced = engine_.continue_prompt(request.messages, base.n_messages - 1, prefix, options, false);
            }
            if (!spliced) {
                base = SessionData::TurnEnd{};
            }
            tokens = spliced ? std::move(spliced->tokens) : engine_.render_prompt(request.messages, options, false).tokens;
        }
        const size_t need = tokens.size() + engine_.closing_headroom();
        if (need > old.context_tokens) {
            throw ApiError(409, "context_full",
                           "the conversation is " + std::to_string(tokens.size()) + " tokens; with the end-of-turn marker it needs " +
                               std::to_string(need) + " tokens of context, and the session's context has " + std::to_string(old.context_tokens) +
                               ". Send PATCH {\"context_tokens\": N} first. Nothing was changed.",
                           {Issue{"context_tokens", "needed_tokens", std::to_string(need)}});
        }
        // A session that never held anything gets its context here, like at its first continuation.
        s.last_used = std::chrono::steady_clock::now();
        if (!s.ctx && !tokens.empty()) {
            require_resident_slot();
            s.ctx = create_context(old.context_tokens);   // 409 vram_full, nothing changed
        }

        // The KV state: what the context holds stays when the new stream begins with it. Otherwise the
        // context goes back to the nearest checkpoint inside the common prefix, or to nothing. The tokens
        // after that are processed by the next continuation.
        const size_t common = common_prefix(tokens, old.tokens);
        const bool same_stream = tokens == old.tokens;
        size_t held = s.ctx ? old.held : 0;
        if (s.ctx && old.held > common) {
            held = rewind_context(s, common);
        }

        SessionData next = old;
        next.messages.clear();
        EtagStream hash;
        for (const Message & m : request.messages) {
            hash.append(m.raw);
            next.messages.push_back(m.raw);
        }
        next.hash_state = hash.state();
        next.etag = hash.etag();
        next.tokens = std::move(tokens);
        next.held = held;
        next.prompt_key = next.tokens.empty() ? std::string() : key;
        next.options = options_json(options);
        std::erase_if(next.turn_ends, [&](const SessionData::TurnEnd & end) { return end.n_messages > base.n_messages || end.n_tokens > base.n_tokens; });
        if (n > 0 && n != base.n_messages) {
            next.turn_ends.push_back(SessionData::TurnEnd{n, next.tokens.size()});
        }
        if (same_messages != n || n != old.messages.size()) {
            next.last_stop_reason.clear();
        }
        next.updated_at = now_rfc3339();
        if (!same_stream) {
            next.state.reset();   // a copy on disk is of the old stream
        }
        const size_t old_messages = old.messages.size();
        const size_t old_tokens = old.tokens.size();
        const size_t old_held = old.held;
        store_.write_meta(next);
        if (!same_stream && s.on_disk) {
            store_.remove_state(s.data.id);
            s.on_disk = false;
        }
        s.data = std::move(next);
        record(s, "rewritten", Tier::vram,
               "messages " + std::to_string(old_messages) + " -> " + std::to_string(n) + ", tokens " + std::to_string(old_tokens) + " -> " +
                   std::to_string(s.data.tokens.size()) + " (" + std::to_string(common) + " in common), kv_tokens " + std::to_string(old_held) +
                   " -> " + std::to_string(held));
        persist(s);
        return resource(s);
    });
}

// ---- POST /sessions/{id}/fork ------------------------------------------------------------------------

Json Service::fork(const std::string & id, const ForkRequest & request, const std::optional<std::vector<ETag>> & if_match) {
    return thread_.run([&] {
        const SessionPtr parent = find(id);
        if (!parent) {
            not_found(id);
        }
        if (parent->busy) {
            session_busy(id);
        }
        const std::shared_lock lk(parent->mutex);
        check_precondition(*parent, request.etag, if_match);
        const bool parked = request.tier && *request.tier != Tier::vram;
        // A live copy is made from the parent's context. A parked copy is made from whatever state the parent
        // has, in any tier, and takes no VRAM; a parent without a state is not copied.
        const bool copyable = parked ? parent->tier() != Tier::none : parent->tier() == Tier::vram;
        if (!copyable) {
            not_resident(parent->tier());
        }
        const SessionData & from = parent->data;
        const uint32_t context_tokens = request.context_tokens.value_or(from.context_tokens);
        if (context_tokens < from.tokens.size() + engine_.closing_headroom()) {
            throw ApiError(409, "context_too_small",
                           "the session holds " + std::to_string(from.tokens.size()) + " tokens; a context of " + std::to_string(context_tokens) +
                               " cannot hold them and the end-of-turn marker");
        }

        auto child = std::make_shared<Session>();
        child->data = from;
        child->data.id = random_id();
        child->data.created_at = child->data.updated_at = now_rfc3339();
        child->data.context_tokens = context_tokens;
        child->data.usage = Usage{};
        child->data.history.clear();
        child->data.state.reset();
        child->data.snapshots.clear();
        child->data.tier = Tier::vram;
        if (parked) {
            std::vector<uint8_t> blob;
            if (from.held > 0) {
                if (!cfg_.state_moves) {
                    throw ApiError(400, "fork_not_supported", "a parked copy is a saved state, and this server does not use saved states (--state-moves off)");
                }
                if (parent->ctx) {
                    blob = engine_.save_state(parent->ctx);
                } else if (!parent->blob.empty()) {
                    blob = parent->blob;
                } else {
                    blob = store_.read_state(id);
                    if (describe_state(blob) != from.state) {
                        throw ApiError(409, "state_lost", "state.bin of session " + id + " does not match its record; nothing was copied");
                    }
                }
            }
            if (*request.tier == Tier::memory && cfg_.memory_budget > 0 && ram_bytes() + blob.size() > cfg_.memory_budget) {
                throw ApiError(409, "memory_full",
                               "the copy of " + std::to_string(blob.size()) + " bytes does not fit into the RAM budget (" + std::to_string(ram_bytes()) +
                                   " of " + std::to_string(cfg_.memory_budget) + " bytes in use). Nothing was changed.")
                    .retry_after(1);
            }
            if (*request.tier == Tier::disk && cfg_.disk_budget > 0 && disk_bytes() + blob.size() > cfg_.disk_budget) {
                throw ApiError(409, "disk_full",
                               "the copy of " + std::to_string(blob.size()) + " bytes does not fit into the disk budget (" + std::to_string(disk_bytes()) +
                                   " of " + std::to_string(cfg_.disk_budget) + " bytes in use). Nothing was changed.")
                    .retry_after(1);
            }
            if (!blob.empty()) {
                child->data.state = describe_state(blob);
            }
            if (*request.tier == Tier::disk && !blob.empty()) {
                store_.create_session(child->data.id);
                try {
                    store_.write_state(child->data.id, blob);
                } catch (...) {
                    store_.remove_session(child->data.id);
                    throw;
                }
                child->on_disk = true;
            } else if (!blob.empty()) {
                child->blob = std::move(blob);
            }
        } else if (parent->ctx) {
            // the copy: the state of the parent's context, serialized and loaded into a context of the fork.
            // Serializing reads the parent's context and changes nothing in it.
            require_resident_slot();
            const ContextId fresh = create_context(context_tokens);   // 409 vram_full, nothing changed
            CtxGuard guard{engine_, fresh};
            bool copied = false;
            if (cfg_.state_moves && from.held > 0) {
                std::string why;
                const std::vector<uint8_t> state = engine_.save_state(parent->ctx);
                copied = restore_into(fresh, state, from.held, std::nullopt, why);
                if (!copied) {
                    log_line("session " + id + ": the state copied into the fork does not validate (" + why + "); the tokens are prefetched again");
                    engine_.clear(fresh);
                }
            }
            if (!copied && from.held > 0) {
                const std::vector<Token> covered(from.tokens.begin(), from.tokens.begin() + std::ptrdiff_t(from.held));
                engine_.prefill(fresh, covered);
            }
            child->ctx = fresh;
            guard.keep = true;
        }
        record(*child, "forked", Tier::none, "from " + id);
        child->data.tier = child->tier();
        try {
            if (!child->on_disk) {
                store_.create_session(child->data.id);
            }
            store_.write_meta(child->data);
        } catch (...) {
            discard_context(*child);
            throw;
        }
        const std::scoped_lock reg(registry_mutex_);
        sessions_[child->data.id] = child;
        return resource(*child);
    });
}

}   // namespace kv

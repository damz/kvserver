// service_edit.cpp - the calls that change a conversation without generating: PUT messages (the
// conversation is replaced and the KV state is cut back to what the old and the new one share) and
// fork (a second session with a copy of the state). And the checkpoints that make the first one cheap.
//
// A state of this model cannot be cut back: its recurrent part has no rollback. The only way to a
// state of fewer tokens is a state that was serialized when the context held that many. Those are the
// checkpoints: the state at the start of a turn (the round trip of --canonical-state serializes it
// anyway), the state after the system messages that open a conversation, and, with
// --checkpoint-interval, states at regular distances while a prompt is processed.
#include "service.h"

#include <algorithm>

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
            total += c.state->size();
        }
    }
    return total;
}

// The caller holds the unique lock of `s`. A session keeps its lowest checkpoint (the one a compacted
// conversation goes back to) and its newest ones. Over the budget of all sessions the oldest go first.
void Service::add_checkpoint(Session & s, size_t held, std::shared_ptr<const std::vector<uint8_t>> state) {
    // one session never holds more than its share of the budget: a state larger than that is not kept at all
    const uint64_t session_limit = cfg_.checkpoint_budget / 100 * std::min<uint32_t>(cfg_.checkpoint_session_share, 100);
    if (cfg_.checkpoints_per_session == 0 || cfg_.checkpoint_budget == 0 || held == 0 || !state) {
        return;
    }
    if (state->size() > session_limit) {
        log_line("session " + s.data.id + ": no checkpoint at " + std::to_string(held) + " tokens: its " + std::to_string(state->size() >> 20) +
                 " MiB are more than the share of one session (" + std::to_string(session_limit >> 20) + " MiB)");
        return;
    }
    std::erase_if(s.checkpoints, [&](const Session::Checkpoint & c) { return c.held == held; });
    Session::Checkpoint fresh{held, std::move(state), ++checkpoints_made_};
    s.checkpoints.insert(std::upper_bound(s.checkpoints.begin(), s.checkpoints.end(), fresh,
                                          [](const Session::Checkpoint & a, const Session::Checkpoint & b) { return a.held < b.held; }),
                         std::move(fresh));
    const auto session_bytes = [&s] {
        uint64_t total = 0;
        for (const Session::Checkpoint & c : s.checkpoints) {
            total += c.state->size();
        }
        return total;
    };
    // the oldest go first; the lowest one (what a compacted conversation goes back to) is the last to go
    while (s.checkpoints.size() > cfg_.checkpoints_per_session || (s.checkpoints.size() > 1 && session_bytes() > session_limit)) {
        const auto first = s.checkpoints.begin() + (s.checkpoints.size() > 2 ? 1 : 0);
        auto victim = std::min_element(first, s.checkpoints.end(),
                                       [](const Session::Checkpoint & a, const Session::Checkpoint & b) { return a.made < b.made; });
        s.checkpoints.erase(victim);
    }
    // the budget of all sessions
    std::vector<SessionPtr> all;
    {
        const std::scoped_lock reg(registry_mutex_);
        for (const auto & [id, other] : sessions_) {
            all.push_back(other);
        }
    }
    for (;;) {
        uint64_t total = 0;
        Session * owner = nullptr;
        size_t index = 0;
        uint64_t oldest = UINT64_MAX;
        for (const SessionPtr & other : all) {
            for (size_t i = 0; i < other->checkpoints.size(); i++) {
                total += other->checkpoints[i].state->size();
                if (other->checkpoints[i].made < oldest) {
                    oldest = other->checkpoints[i].made;
                    owner = other.get();
                    index = i;
                }
            }
        }
        if (total <= cfg_.checkpoint_budget || !owner) {
            return;
        }
        log_line("session " + owner->data.id + ": the checkpoint of " + std::to_string(owner->checkpoints[index].held) +
                 " tokens is dropped (the checkpoints hold " + std::to_string(total >> 20) + " MiB, the budget is " +
                 std::to_string(cfg_.checkpoint_budget >> 20) + " MiB)");
        if (owner == &s) {
            owner->checkpoints.erase(owner->checkpoints.begin() + std::ptrdiff_t(index));
        } else {
            const std::unique_lock lk(owner->mutex);
            owner->checkpoints.erase(owner->checkpoints.begin() + std::ptrdiff_t(index));
        }
    }
}

void Service::forget_checkpoints_after(Session & s, size_t held) {
    std::erase_if(s.checkpoints, [&](const Session::Checkpoint & c) { return c.held > held; });
}

size_t Service::rewind_context(Session & s, size_t at_most) {
    if (!s.ctx) {
        return 0;
    }
    for (size_t i = s.checkpoints.size(); i-- > 0;) {
        const Session::Checkpoint & c = s.checkpoints[i];
        if (c.held > at_most) {
            continue;
        }
        std::string why = "state moves are off";
        if (cfg_.state_moves && engine_.state_matches(*c.state, c.held, why) && engine_.reload_state(s.ctx, *c.state, why) &&
            engine_.context_holds(s.ctx, c.held)) {
            return c.held;
        }
        log_line("session " + s.data.id + ": the checkpoint of " + std::to_string(c.held) + " tokens does not load (" + why + "); it is dropped");
        s.checkpoints.erase(s.checkpoints.begin() + std::ptrdiff_t(i));
    }
    engine_.clear(s.ctx);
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
        if (!s.ctx && !tokens.empty()) {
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
        forget_checkpoints_after(s, common);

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
        if (parent->tier() != Tier::vram) {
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
        child->data.tier = Tier::vram;
        if (parent->ctx) {
            // the copy: the state of the parent's context, serialized and loaded into a context of the fork.
            // Serializing reads the parent's context and changes nothing in it.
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
        try {
            store_.create_session(child->data.id);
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

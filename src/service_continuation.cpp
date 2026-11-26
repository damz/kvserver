#include "service.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace kv {

namespace {

double ms_since(const std::chrono::steady_clock::time_point & t0) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return std::round(ms * 10.0) / 10.0;
}

// true when `longer` begins with exactly `prefix`
bool starts_with(const std::vector<Token> & longer, const std::vector<Token> & prefix) {
    return longer.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), longer.begin());
}

}   // namespace

// Puts the session into a context of `capacity` tokens. The context covers the first Session::held
// stored tokens when a state was reused or restored ("reused" / "moved") and is empty when
// everything has to be fed again ("reprefilled"). The caller holds engine_mutex_ and the session's
// unique lock.
//
// A live context and a restored one do not compute exactly the same above the sliding window: the
// live one keeps masked cells of the window that a saved state does not contain, and the attention
// kernel sums a different number of rows. With --canonical-state on (the default) the state of a
// session that is already live makes a round trip at the start of every turn, in its own context: every
// turn then continues from a restored state, so no reply depends on where its state was before. When
// the context has to grow, or the round trip fails, the state goes through memory instead and the
// session is promoted like any parked one.
StateSource Service::seat(Session & s, uint32_t capacity, std::vector<std::string> & evicted, bool & grown, bool & grow_by_copy) {
    const size_t n = s.data.held;   // what a restored state has to hold
    ContextId old = s.ctx;
    if (old && cfg_.canonical_state && cfg_.state_moves && n > 0) {
        grown = engine_.context_capacity(old) < capacity;
        std::vector<uint8_t> state = engine_.save_state(old);
        std::string why;
        if (!grown && engine_.state_matches(state, n, why) && engine_.reload_state(old, state, why) && engine_.context_holds(old, n)) {
            return StateSource::moved;
        }
        if (!grown) {
            log_line("session " + s.data.id + ": its state did not survive the round trip in its own context (" + why +
                     "); it is promoted again from memory");
        }
        s.blob = std::move(state);
        s.data.state.reset();
        discard_context(s);
        try {
            return seat_parked(s, capacity, evicted, grown, grow_by_copy);
        } catch (...) {
            // the turn did not happen: the session stays parked in memory with an honest record
            if (!s.blob.empty() && !s.data.state) {
                s.data.state = describe_state(s.blob);
            }
            persist(s);
            throw;
        }
    }
    if (old && engine_.context_capacity(old) >= capacity) {
        return StateSource::reused;
    }
    grown = old != 0 && engine_.context_capacity(old) < capacity;
    return seat_parked(s, capacity, evicted, grown, grow_by_copy);
}

// The session has no live context (`s.ctx` is 0) or needs a larger one.
StateSource Service::seat_parked(Session & s, uint32_t capacity, std::vector<std::string> & evicted, bool & grown, bool & grow_by_copy) {
    const size_t n = s.data.held;
    const ContextId old = s.ctx;

    // A new context that receives a copy of the state of the old one: growth, or the canonical round
    // trip. Without room for both contexts the state is rebuilt in the new context instead.
    if (old && cfg_.state_moves && n > 0) {
        ContextId fresh = 0;
        try {
            fresh = make_room_and_create(capacity, &s, evicted);
        } catch (const ApiError & e) {
            if (e.code() != "vram_full") {
                throw;
            }
        }
        if (fresh) {
            CtxGuard guard{engine_, fresh};
            std::string why;
            const std::vector<uint8_t> state = engine_.save_state(old);
            const bool ok = restore_into(fresh, state, n, std::nullopt, why);
            engine_.free_context(old);
            s.ctx = fresh;
            guard.keep = true;
            if (ok) {
                grow_by_copy = grown;
                return StateSource::moved;
            }
            log_line("session " + s.data.id + ": the state copied into a new context does not validate (" + why +
                     "); the tokens are prefetched again");
            return StateSource::reprefilled;
        }
    }

    // Rebuild: into a larger context, or into a new one for a session that was parked or has no state.
    if (old) {
        free_with_room(s, capacity, evicted);
    }
    s.ctx = make_room_and_create(capacity, &s, evicted);
    bool restored = false;
    const bool parked = !s.blob.empty() || s.on_disk;
    if (!old && cfg_.state_moves && parked && n > 0) {
        std::string why;
        // the copy in RAM is the freshest one (canonical parking leaves no copy on disk anyway)
        const std::vector<uint8_t> state = !s.blob.empty() ? s.blob : store_.read_state(s.data.id);
        restored = restore_into(s.ctx, state, n, s.data.state, why);
        if (restored) {
            s.blob.clear();   // a copy on disk is kept until the tokens change
            s.blob.shrink_to_fit();
            grow_by_copy = grown;
        } else {
            log_line("session " + s.data.id + ": the parked state does not validate (" + why + "); the tokens are prefetched again");
            drop_copies(s);
        }
    }
    return restored ? StateSource::moved : StateSource::reprefilled;
}

Json Service::continuation(const std::string & id, const ContinuationRequest & request,
                           const std::optional<std::vector<ETag>> & if_match) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::scoped_lock op(engine_mutex_);
    const SessionPtr s = find(id);
    if (!s) {
        not_found(id);
    }

    // 1. Preconditions, then a snapshot of the record. Nothing has been changed before this point.
    std::vector<Json> stored_messages;
    std::vector<Token> stored_tokens;
    uint32_t capacity = 0;
    size_t held = 0;
    Tier tier_before = Tier::none;
    {
        const std::shared_lock lk(s->mutex);
        const bool in_body = request.etag.has_value();
        const bool in_header = if_match.has_value();
        if (!in_body && !in_header) {
            precondition_required();
        }
        const bool body_ok = !in_body || *request.etag == s->data.etag;
        const bool header_ok = !in_header || if_match_satisfied(*if_match, s->data.etag);
        if (!body_ok || !header_ok) {
            precondition_failed(in_body && in_header && !if_match_satisfied(*if_match, *request.etag));
        }
        stored_messages = s->data.messages;
        stored_tokens = s->data.tokens;
        capacity = s->data.context_tokens;
        held = s->data.held;
        tier_before = s->tier();
    }

    // 2. Rendering and capacity: pure functions of the engine and of the record.
    std::vector<Message> all;
    for (const Json & m : stored_messages) {
        all.push_back(message_view(m));
    }
    all.insert(all.end(), request.messages.begin(), request.messages.end());
    // The stored token stream is the authority for everything up to the last reply: it is what the context
    // holds (the model's sampled ids, which tokenizing the reply text again would not give). The template
    // only supplies what comes after. Without stored tokens, or when the reply is not found in the
    // rendering, the whole conversation is rendered and tokenized.
    const std::vector<Token> rendered = [&] {
        if (stored_tokens.empty()) {
            return engine_.render_prompt(all);
        }
        const std::optional<std::vector<Token>> spliced = engine_.continue_prompt(all, stored_messages.size() - 1, stored_tokens);
        return spliced ? *spliced : engine_.render_prompt(all);
    }();
    const size_t need = rendered.size() + size_t(request.gen.max_tokens) + engine_.closing_headroom();
    uint64_t wanted = capacity;
    while (wanted < need) {
        wanted *= 2;
    }
    if (wanted > cfg_.limits.max_context_tokens) {
        throw ApiError(409, "context_overflow",
                       "the request needs " + std::to_string(need) + " tokens of context (prompt, generated tokens, end-of-turn marker); " +
                           "the session has " + std::to_string(capacity) + " and growing it would exceed the maximum of " +
                           std::to_string(cfg_.limits.max_context_tokens) + ". Nothing was changed.");
    }

    // 3. A context of that capacity, covering the stored tokens when a state could be reused.
    const ContextId original = s->ctx;   // only a writer changes it, and engine_mutex_ makes us the only one
    StateSource source = StateSource::reprefilled;
    bool grown = false;
    bool grow_by_copy = false;
    bool prefix_mismatch = false;
    bool engine_touched = false;
    std::vector<std::string> evicted;
    double t_seat = 0, t_prefill = 0, t_generate = 0;
    try {
        {
            const std::unique_lock lk(s->mutex);
            source = seat(*s, uint32_t(wanted), evicted, grown, grow_by_copy);
        }
        t_seat = ms_since(t0);
        engine_touched = true;
        // The first turn of an empty session builds nothing: its context was simply not needed before.
        if (stored_tokens.empty() && tier_before == Tier::vram) {
            source = StateSource::reused;
        }

        // 4. What the cache does not cover yet: the pending token, the end-of-turn marker, the new messages.
        //    The rendered conversation must extend the stored tokens; otherwise everything is fed again.
        std::vector<Token> delta;
        bool cached = source != StateSource::reprefilled;
        if (cached && starts_with(rendered, stored_tokens) && held < rendered.size()) {
            delta.assign(rendered.begin() + std::ptrdiff_t(held), rendered.end());
        } else {
            // `cached` with nothing to feed cannot happen after a turn (a pending token always remains);
            // it means the context has no logits to generate from, so it is rebuilt.
            prefix_mismatch = cached && !starts_with(rendered, stored_tokens);
            if (prefix_mismatch) {
                log_line("session " + id + ": the rendered conversation does not extend the stored tokens; everything is prefetched again");
            }
            cached = false;
            source = StateSource::reprefilled;
            engine_.prefill(s->ctx, rendered);
        }

        // 5. Generate. The engine separates the processing of the new tokens from the sampling, so that
        //    `prefill` is the time at which the prompt was processed, wherever that happened.
        const Generation gen = engine_.continue_generation(s->ctx, delta, request.gen);
        t_generate = ms_since(t0);
        t_prefill = t_generate - gen.generate_ms;

        // 6. The token stream of the session is the stream of its context plus the pending token: the
        //    prompt and everything the model sampled, up to the last one, which is not fed yet.
        std::vector<Token> stream = rendered;
        stream.insert(stream.end(), gen.tokens.begin(), gen.tokens.end());
        if (gen.held > stream.size() || gen.held + 1 < stream.size()) {
            throw std::runtime_error("the engine holds " + std::to_string(gen.held) + " tokens for a stream of " +
                                     std::to_string(stream.size()));
        }

        // 6b. The reply as it is stored and returned: the model's thinking, when it wrote any, is kept
        //     apart from the answer. The etag covers this message.
        Json reply_json{{"role", "assistant"}, {"content", gen.content}};
        if (!gen.reasoning.empty()) {
            reply_json["reasoning_content"] = gen.reasoning;
        }

        // 7. Commit: the record first, then the session.
        std::string etag;
        uint32_t new_capacity = 0;
        {
            const std::unique_lock lk(s->mutex);
            SessionData next_data = s->data;
            EtagStream hash(next_data.hash_state);
            for (const Message & m : request.messages) {
                hash.append(m.raw);
                next_data.messages.push_back(m.raw);
            }
            hash.append(reply_json);
            next_data.messages.push_back(reply_json);
            next_data.hash_state = hash.state();
            next_data.etag = hash.etag();
            next_data.tokens = std::move(stream);
            next_data.held = gen.held;
            next_data.context_tokens = uint32_t(wanted);
            next_data.usage.prompt_tokens += int64_t(rendered.size());
            next_data.usage.generation_tokens += int64_t(gen.tokens.size());
            next_data.usage.cached_tokens += int64_t(cached ? held : 0);
            next_data.usage.requests += 1;
            next_data.updated_at = now_rfc3339();
            next_data.tier = Tier::vram;
            next_data.state.reset();   // a copy on disk or in RAM is from before this turn
            store_.write_meta(next_data);
            if (s->on_disk) {
                store_.remove_state(s->data.id);
                s->on_disk = false;
            }
            s->blob.clear();
            s->blob.shrink_to_fit();
            etag = next_data.etag;
            new_capacity = next_data.context_tokens;
            s->data = std::move(next_data);
            touch(*s);
        }

        Json evicted_json = Json::array();
        for (const std::string & e : evicted) {
            evicted_json.push_back(e);
        }
        const Json usage{{"prompt_tokens", rendered.size()},
                          {"generation_tokens", gen.tokens.size()},
                          {"total_tokens", rendered.size() + gen.tokens.size()}};
        const Json diagnostics{{"state_source", name(source)},
                               {"cached_tokens", cached ? held : 0},
                               {"grown", grown},
                               {"grow_by_copy", grow_by_copy},
                               {"prefix_mismatch", prefix_mismatch},
                               {"evicted", evicted_json},
                               {"stop_reason", gen.stopped_at_limit ? "length" : "stop"},
                               {"timings_ms", Json{{"seat", t_seat}, {"prefill", t_prefill}, {"generate", t_generate}, {"total", ms_since(t0)}}}};
        return Json{{"etag", etag},
                     {"message", reply_json},
                     {"usage", usage},
                     {"context_tokens", new_capacity},
                     {"diagnostics", diagnostics}};
    } catch (...) {
        // The engine's state is unknown, or the record could not be written. The record (messages,
        // tokens, etag) is untouched; a context that was fed or created on the way is released, and the
        // session keeps whatever parked copy it still has.
        try {
            const std::unique_lock lk(s->mutex);
            if (engine_touched || s->ctx != original) {
                discard_context(*s);
                persist(*s);
            }
        } catch (const std::exception & e) {
            log_line("session " + id + ": could not record the loss of its state: " + e.what());
        }
        throw;
    }
}

}   // namespace kv

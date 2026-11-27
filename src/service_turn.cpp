// service_turn.cpp - a turn from the request to the committed reply, and the scheduler that advances
// the turns in rounds on the engine thread.
#include "service.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kv {

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(const Clock::time_point & a, const Clock::time_point & b) {
    const double ms = std::chrono::duration<double, std::milli>(b - a).count();
    return std::round(ms * 10.0) / 10.0;
}

double seconds_between(const Clock::time_point & a, const Clock::time_point & b) { return std::chrono::duration<double>(b - a).count(); }

// true when `longer` begins with exactly `prefix`
bool starts_with(const std::vector<Token> & longer, const std::vector<Token> & prefix) {
    return longer.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), longer.begin());
}

}   // namespace

Json options_json(const PromptOptions & options) {
    return Json{{"tools", options.tools}, {"tool_choice", options.tool_choice}, {"parallel_tool_calls", options.parallel_tool_calls},
                 {"thinking_effort", options.effort}};
}

PromptOptions options_from(const Json & stored) {
    PromptOptions options;
    if (stored.is_object()) {
        options.tools = stored.value("tools", Json::array());
        options.tool_choice = stored.value("tool_choice", std::string("auto"));
        options.parallel_tool_calls = stored.value("parallel_tool_calls", true);
        options.effort = stored.value("thinking_effort", std::string());
    }
    return options;
}

namespace {

ApiError cancelled_error() { return ApiError(499, "cancelled", "the request was cancelled before it produced a reply; the session is unchanged"); }

}   // namespace

bool cut_at_stop(std::string & text, const std::vector<std::string> & stop) {
    size_t cut = std::string::npos;
    for (const std::string & s : stop) {
        if (!s.empty()) {
            cut = std::min(cut, text.find(s));
        }
    }
    if (cut == std::string::npos) {
        return false;
    }
    text.resize(cut);
    return true;
}

size_t safe_length(const std::string & text, const std::vector<std::string> & stop) {
    size_t hold = 0;
    for (const std::string & s : stop) {
        for (size_t len = std::min(s.size() - (s.empty() ? 0 : 1), text.size()); len > hold; len--) {
            if (text.compare(text.size() - len, len, s, 0, len) == 0) {
                hold = len;
                break;
            }
        }
    }
    return text.size() - hold;
}

// ---- Turn: the side of the thread that waits ----------------------------------------------------------

void Turn::wait_started() {
    std::unique_lock lk(mutex_);
    cv_.wait(lk, [this] { return started_ || done_; });
    if (!started_ && error_) {
        std::rethrow_exception(error_);
    }
}

bool Turn::wait_tokens(size_t have, std::chrono::milliseconds timeout, std::vector<Token> & out) {
    std::unique_lock lk(mutex_);
    cv_.wait_for(lk, timeout, [&] { return done_ || sampled_.size() > have; });
    out.clear();
    if (sampled_.size() > have) {
        out.assign(sampled_.begin() + std::ptrdiff_t(have), sampled_.end());
    }
    return done_;
}

Json Turn::result() {
    const std::scoped_lock lk(mutex_);
    if (error_) {
        std::rethrow_exception(error_);
    }
    return result_;
}

std::string Turn::tool_call_id(size_t index) {
    const std::scoped_lock lk(mutex_);
    while (call_ids_.size() <= index) {
        call_ids_.push_back("call_" + random_id().substr(0, 24));
    }
    return call_ids_[index];
}

// ---- submission ------------------------------------------------------------------------------------

TurnPtr Service::submit(TurnRequest request) {
    if (stopping_.load()) {
        throw ApiError(503, "shutting_down", "the server is stopping; retry later").retry_after(5);
    }
    if (queued_.load() >= cfg_.max_queue) {
        thread_.run([this] { counters_.queue_rejections++; });
        throw ApiError(429, "queue_full",
                       "the server already has " + std::to_string(cfg_.max_queue) + " requests waiting; retry after the delay in Retry-After")
            .retry_after(2);
    }
    auto w = std::make_shared<Work>();
    w->turn = TurnPtr(new Turn(std::move(request)));
    w->queued_at = Clock::now();
    queued_++;
    in_flight_++;
    thread_.run([&] {
        // by priority, then by arrival
        auto at = waiting_.end();
        for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
            if ((*it)->turn->request().priority < w->turn->request().priority) {
                at = it;
                break;
            }
        }
        waiting_.insert(at, w);
    });
    return w->turn;
}

Json Service::continuation(const std::string & id, const ContinuationRequest & request, const std::optional<std::vector<ETag>> & if_match) {
    TurnRequest r;
    r.session = id;
    r.etag = request.etag;
    r.if_match = if_match;
    r.messages = request.messages;
    r.gen = request.gen;
    r.options = request.options;
    r.commit = request.commit;
    r.pin = request.pin;
    const TurnPtr turn = submit(std::move(r));
    std::vector<Token> ignored;
    while (!turn->wait_tokens(SIZE_MAX, std::chrono::milliseconds(1000), ignored)) {
    }
    return turn->result();
}

// ---- starting a turn -------------------------------------------------------------------------------

// Checks everything a turn needs and gives it its context. A turn changes neither the tier of its
// session nor the capacity of its context: a session that is not in vram, or whose context is too
// small, is refused, and the answer says which explicit call makes the turn possible.
Service::StartOutcome Service::start(Work & w) {
    const TurnRequest & r = w.turn->request();
    const SessionPtr found = find(r.session);
    if (!found) {
        not_found(r.session);
    }
    if (found->busy) {
        return StartOutcome::blocked;   // one turn at a time per session: it waits, and its precondition is checked then
    }
    Session & s = *found;
    if (r.gen.thinking_budget && !engine_.thinking_budget_supported()) {
        throw ApiError(400, "thinking_budget_not_supported",
                       "this model's vocabulary does not have the markers of a thinking block as single tokens: thinking.budget_tokens cannot be enforced");
    }
    if (!r.commit && !cfg_.state_moves) {
        throw ApiError(400, "ephemeral_not_supported",
                       "an ephemeral turn ends by loading the state of its start back, and this server does not use saved states (--state-moves off)");
    }
    // Preconditions. Nothing has been changed before this point.
    check_precondition(s, r.etag, r.if_match);
    if (s.tier() != Tier::vram) {
        not_resident(s.tier());
    }

    std::vector<Message> all;
    for (const Json & m : s.data.messages) {
        all.push_back(message_view(m));
    }
    const size_t stored_count = all.size();
    all.insert(all.end(), r.messages.begin(), r.messages.end());
    // A request without messages asks for the reply to what the session holds (PUT messages stored a
    // conversation that ends with a user message or a tool result).
    if (r.messages.empty() && (all.empty() || all.back().role == Role::assistant)) {
        throw ApiError(409, "nothing_to_answer",
                       "the request has no messages, and the session's conversation " +
                           std::string(all.empty() ? "is empty" : "ends with a reply of the assistant") + ". Nothing was changed.");
    }

    // Rendering and capacity: pure functions of the engine and of the record.
    // The stored token stream is the authority for everything up to the last reply: it is what the context
    // holds (the model's sampled ids, which tokenizing the reply text again would not give). The template
    // only supplies what comes after. Without stored tokens, when the reply is not found in the rendering,
    // or when the tools of the request are not the ones the tokens were rendered with, the whole
    // conversation is rendered and tokenized.
    const std::vector<Token> & stored_tokens = s.data.tokens;
    const std::string prompt_key = engine_.prompt_key(r.options);
    const bool same_tools = prompt_key == s.data.prompt_key;
    if (!stored_tokens.empty() && same_tools && stored_count > 0) {
        std::optional<Prompt> spliced = engine_.continue_prompt(all, stored_count - 1, stored_tokens, r.options);
        w.prompt = spliced ? std::move(*spliced) : engine_.render_prompt(all, r.options);
    } else {
        w.prompt = engine_.render_prompt(all, r.options);
    }
    const size_t need = w.prompt.tokens.size() + size_t(r.gen.max_tokens) + engine_.closing_headroom();
    if (need > s.data.context_tokens) {
        throw ApiError(409, "context_full",
                       "the request needs " + std::to_string(need) + " tokens of context (" + std::to_string(w.prompt.tokens.size()) +
                           " of prompt, " + std::to_string(r.gen.max_tokens) + " of max_tokens, " + std::to_string(engine_.closing_headroom()) +
                           " for the end-of-turn marker); the session's context has " + std::to_string(s.data.context_tokens) +
                           ". A continuation never grows a context: send PATCH {\"context_tokens\": N} with N of at least " +
                           std::to_string(need) + " (the maximum is " + std::to_string(cfg_.limits.max_context_tokens) +
                           "), or lower max_tokens. Nothing was changed.",
                       {Issue{"context_tokens", "needed_tokens", std::to_string(need)}});
    }

    // The context of a session that never held anything is created by its first turn.
    const bool had_context = s.ctx != 0;
    s.last_used = Clock::now();
    if (!had_context) {
        require_resident_slot();
        const std::unique_lock lk(s.mutex);
        s.ctx = create_context(s.data.context_tokens);   // 409 vram_full, nothing changed
        w.created_context = true;
    }

    // From here on the turn owns the session.
    w.s = found;
    w.started_at = Clock::now();
    s.busy = true;
    w.held_before = s.data.held;
    w.prompt_key = prompt_key;
    try {
        // A live context and a restored one do not compute exactly the same above the sliding window:
        // the live one keeps masked cells of the window that a saved state does not contain, and the
        // attention kernel sums a different number of rows. With --canonical-state on (the default) the
        // snapshot of the start of the turn (the sliding-window cells and the recurrent state: 164 MiB at
        // any depth) is taken and loaded back in place, so every turn continues from the layout of a
        // restored state and no reply depends on where its state was before. The full-attention cells do
        // not move. The tier does not change. When the snapshot does not load, the context is rebuilt
        // from the tokens and the turn fails.
        w.source = StateSource::reused;
        const bool canonicalize = cfg_.canonical_state || !r.commit;
        const bool retains = cfg_.checkpoints_per_session > 0 && cfg_.checkpoint_budget > 0;
        if (had_context && cfg_.state_moves && w.held_before > 0 && (canonicalize || retains || r.pin)) {
            const auto t0 = Clock::now();
            // kept in host RAM only when the session retains it; otherwise the engine may keep it on the device alone
            const std::shared_ptr<const Snapshot> snap = engine_.snapshot(s.ctx, retains || r.pin);
            std::string why;
            bool ok = snap->held == w.held_before;
            if (!ok) {
                why = "the snapshot covers " + std::to_string(snap->held) + " tokens, the session has " + std::to_string(w.held_before);
            }
            if (ok && canonicalize) {
                ok = engine_.rollback(s.ctx, *snap, why) && engine_.context_holds(s.ctx, w.held_before);
            }
            if (ok) {
                w.pre_snapshot = snap;
                w.t_snapshot = ms_between(t0, Clock::now());
                if (canonicalize) {
                    w.source = StateSource::moved;
                }
            } else {
                log_line("session " + s.data.id + ": its snapshot did not survive the round trip in its own context (" + why +
                         "); the context is rebuilt from the tokens");
                w.fed = true;
                const std::vector<Token> covered(stored_tokens.begin(), stored_tokens.begin() + std::ptrdiff_t(w.held_before));
                engine_.prefill(s.ctx, covered);
                w.fed = false;
                {
                    const std::unique_lock lk(s.mutex);
                    forget_all_checkpoints(s);
                }
                throw ApiError(500, "canonical_state_failed",
                               "the state of the session did not survive its round trip (" + why +
                                   "). The context was rebuilt from the tokens; the session is unchanged and still in vram. Retry.");
            }
        }
        w.t_seat = ms_between(w.queued_at, Clock::now());
        // What the cache does not cover yet: the pending token, the end-of-turn marker, the new messages.
        // The rendered conversation must extend the stored tokens; otherwise everything is fed again.
        if (stored_tokens.empty()) {
            w.next = 0;
        } else if (same_tools && starts_with(w.prompt.tokens, stored_tokens) && w.held_before < w.prompt.tokens.size()) {
            w.next = w.held_before;
            if (r.commit && w.pre_snapshot) {
                const std::unique_lock lk(s.mutex);
                add_checkpoint(s, w.held_before, w.pre_snapshot, r.pin);
                thin_checkpoints(s, w.held_before);
                enforce_checkpoint_budget(s);
            }
        } else {
            // The context holds tokens that the prompt does not begin with. The full-attention cells after
            // the common prefix are overwritten by this prompt: the context goes back to the nearest
            // snapshot inside what the two streams share, or to nothing. An ephemeral turn first keeps a
            // full state, because it has to give the cells back.
            w.prefix_mismatch = true;
            w.common = size_t(std::mismatch(w.prompt.tokens.begin(), w.prompt.tokens.end(), stored_tokens.begin(), stored_tokens.end()).first -
                              w.prompt.tokens.begin());
            w.source = StateSource::reprefilled;
            if (!r.commit && w.held_before > 0 && cfg_.state_moves) {
                w.pre_state = std::make_shared<const std::vector<uint8_t>>(engine_.save_state(s.ctx));
            }
            w.fed = true;
            w.rewound = true;
            const std::unique_lock lk(s.mutex);
            w.next = rewind_context(s, std::min(w.common, w.prompt.tokens.size() - 1));
            log_line("session " + s.data.id + ": the rendered conversation does not extend the stored tokens" +
                     (same_tools ? "" : " (the options of the prompt changed)") + ": " + std::to_string(w.common) +
                     " tokens in common, " + std::to_string(w.next) + " kept from a snapshot");
        }
        // A context that holds nothing starts from the cache of shared prefixes when it can.
        if (r.commit && cfg_.state_moves && prefix_->enabled() && w.next == 0) {
            seat_from_cache(w, r.options);
        }
        w.reused = w.next;
        // Where the prompt gets a snapshot while it is processed: after the system messages that open
        // the conversation (what a compacted conversation keeps), and every --checkpoint-interval tokens.
        if (r.commit && cfg_.state_moves && cfg_.checkpoints_per_session > 0 && cfg_.checkpoint_budget > 0) {
            size_t system_count = 0;
            while (system_count < all.size() && all[system_count].role == Role::system) {
                system_count++;
            }
            if ((w.next == 0 || w.cache_loaded) && system_count > 0 && system_count < all.size()) {
                const std::vector<Message> opening(all.begin(), all.begin() + std::ptrdiff_t(system_count));
                const std::vector<Token> head = engine_.render_prompt(opening, r.options, false).tokens;
                const size_t shared = size_t(std::mismatch(head.begin(), head.end(), w.prompt.tokens.begin(), w.prompt.tokens.end()).first - head.begin());
                if (shared > 0) {
                    w.marks.push_back(shared);
                    w.compaction_mark = shared;
                }
            }
            for (size_t at = cfg_.checkpoint_interval; cfg_.checkpoint_interval > 0 && at < w.prompt.tokens.size(); at += cfg_.checkpoint_interval) {
                w.marks.push_back(at);
            }
            std::sort(w.marks.begin(), w.marks.end());
            w.marks.erase(std::unique(w.marks.begin(), w.marks.end()), w.marks.end());
            std::erase_if(w.marks, [&](size_t at) { return at <= w.next || at >= w.prompt.tokens.size(); });
        }
    } catch (...) {
        abandon(w);
        w.s = nullptr;
        throw;
    }

    w.phase = Work::Phase::prefill;
    {
        const std::scoped_lock lk(w.turn->mutex_);
        w.turn->start_.session = s.data.id;
        w.turn->start_.state_source = name(w.source);
        w.turn->start_.prompt_tokens = w.prompt.tokens.size();
        w.turn->start_.cached_tokens = w.reused;
        w.turn->start_.context_tokens = s.data.context_tokens;
        w.turn->parser_ = w.prompt.parser;
        w.turn->started_ = true;
    }
    w.turn->cv_.notify_all();
    return StartOutcome::started;
}

// ---- the end of a turn -----------------------------------------------------------------------------

// The turn ends without a reply. The record is untouched, and the context goes back to what the record
// says: the snapshot of the turn's start is loaded and the cells after it are dropped. A turn that cut
// the context back to an earlier snapshot to process a different prompt cannot return the cells it
// overwrote (an ephemeral one kept a full state for that): the record then says what the context holds
// now, and the next turn processes the rest. Without a snapshot a context that was fed cannot be taken
// back: it is released, and the session falls to the tier of the copy it still has, or to none. That
// transition is in the session's history.
void Service::abandon(Work & w) {
    if (!w.s) {
        return;
    }
    Session & s = *w.s;
    try {
        if (w.sampler) {
            engine_.free_sampler(w.sampler);
            w.sampler = 0;
        }
        const std::unique_lock lk(s.mutex);
        if (w.fed && s.ctx) {
            bool restored = false;
            if (w.cache_loaded) {
                // the context holds a state of the cache, which the record does not describe
                engine_.clear(s.ctx);
                if (s.data.held != 0) {
                    s.data.held = 0;
                    forget_all_checkpoints(s);
                    record(s, "rewound", Tier::vram, "a turn ended while it processed a prompt that started from the prefix cache: kv_tokens is now 0");
                    persist(s);
                }
                restored = true;
            } else if (s.data.held == 0) {
                engine_.clear(s.ctx);
                restored = true;
            } else if (w.pre_state) {
                std::string why;
                restored = engine_.reload_state(s.ctx, *w.pre_state, why) && engine_.context_holds(s.ctx, s.data.held);
            } else if (w.rewound) {
                const size_t now_held = engine_.held(s.ctx);
                if (now_held <= s.data.held) {
                    s.data.held = now_held;
                    forget_checkpoints_after(s, now_held);
                    record(s, "rewound", Tier::vram, "a turn ended while it processed a different prompt: kv_tokens is now " + std::to_string(now_held));
                    persist(s);
                    restored = true;
                }
            } else if (w.pre_snapshot) {
                std::string why;
                restored = engine_.rollback(s.ctx, *w.pre_snapshot, why) && engine_.context_holds(s.ctx, s.data.held);
                if (!restored) {
                    log_line("session " + s.data.id + ": the snapshot of the start does not load back (" + why + ")");
                }
            }
            if (!restored) {
                discard_context(s);
                forget_all_checkpoints(s);
                counters_.states_lost++;
                record(s, "state_lost", Tier::vram,
                       "a turn ended while its prompt was being processed and the context could not be taken back");
                persist(s);
            }
        }
    } catch (const std::exception & e) {
        log_line("session " + s.data.id + ": could not restore its context after a failed turn: " + e.what());
        try {
            discard_context(s);
            record(s, "state_lost", Tier::vram, e.what());
            persist(s);
        } catch (const std::exception &) {
        }
    }
    s.busy = false;
    s.last_used = Clock::now();
}

void Service::fail(const WorkPtr & w, std::exception_ptr error) {
    if (w->phase != Work::Phase::waiting) {
        abandon(*w);
    }
    counters_.failed++;
    {
        const std::scoped_lock lk(w->turn->mutex_);
        w->turn->error_ = std::move(error);
        w->turn->done_ = true;
        in_flight_--;
    }
    w->turn->cv_.notify_all();
}

// Commits the reply: the record first, then the session.
void Service::finish(const WorkPtr & wp, const std::string & reason_in) {
    Work & w = *wp;
    Session & s = *w.s;
    const TurnRequest & r = w.turn->request();
    const auto now = Clock::now();
    std::string reason = reason_in;
    try {
        // The token stream of the session is the stream of its context plus the pending token: the
        // prompt and everything the model sampled, up to the last one, which is not fed yet.
        std::vector<Token> stream = w.prompt.tokens;
        stream.insert(stream.end(), w.sampled.begin(), w.sampled.end());
        const size_t held = engine_.held(s.ctx);
        if (held > stream.size() || held + 1 < stream.size()) {
            throw std::runtime_error("the engine holds " + std::to_string(held) + " tokens for a stream of " + std::to_string(stream.size()));
        }

        // The reply as it is stored and returned: the model's thinking and its tool calls are kept apart
        // from the answer. The etag covers this message.
        ParsedReply reply = w.prompt.parser ? w.prompt.parser->parse(w.sampled, reason != "stop" || w.stop_hit) : ParsedReply{};
        if (w.stop_hit) {
            cut_at_stop(reply.content, r.gen.stop);
        }
        // A call whose arguments are not a JSON object (a reply cut inside a call) is not part of the
        // message: the chat template cannot render it, and a session whose history holds one would answer
        // 500 to every later turn. It is reported (`malformed_tool_calls` has its index and
        // `dropped_tool_calls` what the model wrote) and a client must never mistake it for a call it can
        // execute. The stored tokens keep it; the next turn renders the message without it, finds that the
        // stored stream does not extend to it, and goes back to the nearest snapshot.
        Json malformed = Json::array();
        Json dropped = Json::array();
        std::vector<ToolCall> valid_calls;
        for (size_t i = 0; i < reply.tool_calls.size(); i++) {
            reply.tool_calls[i].id = w.turn->tool_call_id(i);
            reply.tool_calls[i].type = "function";
            if (Json::parse(reply.tool_calls[i].function.arguments, nullptr, false).is_object()) {
                valid_calls.push_back(reply.tool_calls[i]);
            } else {
                malformed.push_back(i);
                dropped.push_back(Json{{"index", i}, {"id", reply.tool_calls[i].id}, {"name", reply.tool_calls[i].function.name},
                                        {"arguments", reply.tool_calls[i].function.arguments}});
            }
        }
        reply.tool_calls = std::move(valid_calls);
        if (reason == "stop" && !reply.tool_calls.empty()) {
            reason = "tool_calls";
        }
        Json reply_json{{"role", "assistant"}, {"content", reply.content}};
        if (!reply.reasoning.empty()) {
            reply_json["reasoning_content"] = reply.reasoning;
        }
        if (!reply.tool_calls.empty()) {
            Json calls = Json::array();
            for (const ToolCall & call : reply.tool_calls) {
                calls.push_back(Json{{"id", call.id}, {"type", "function"},
                                      {"function", Json{{"name", call.function.name}, {"arguments", call.function.arguments}}}});
            }
            reply_json["tool_calls"] = calls;
        }

        if (w.sampler) {
            engine_.free_sampler(w.sampler);
            w.sampler = 0;
        }
        const size_t prompt_tokens = w.prompt.tokens.size();
        const size_t cached_tokens = w.reused;
        const size_t reasoning_tokens = w.prompt.parser ? w.prompt.parser->reasoning_tokens(w.sampled) : 0;
        std::string etag;
        if (!r.commit) {
            // An ephemeral turn: nothing is stored. The context is loaded from the state the turn
            // serialized at its start, so the session is what it was before the request, and what the
            // next turn computes does not depend on this one. A context the turn created is released.
            w.fresh.clear();
            abandon(w);
            const std::unique_lock lk(s.mutex);
            if (w.created_context) {
                discard_context(s);
            }
            etag = s.data.etag;
        } else {
            const std::unique_lock lk(s.mutex);
            SessionData next_data = s.data;
            EtagStream hash(next_data.hash_state);
            for (const Message & m : r.messages) {
                hash.append(m.raw);
                next_data.messages.push_back(m.raw);
            }
            hash.append(reply_json);
            next_data.messages.push_back(reply_json);
            next_data.hash_state = hash.state();
            next_data.etag = hash.etag();
            next_data.tokens = std::move(stream);
            next_data.held = held;
            next_data.prompt_key = w.prompt_key;
            next_data.options = options_json(r.options);
            next_data.last_stop_reason = reason;
            // what the old stream and the new one do not share is gone: its ends and its checkpoints
            std::erase_if(next_data.turn_ends, [&](const SessionData::TurnEnd & end) { return end.n_tokens > w.common; });
            next_data.turn_ends.push_back(SessionData::TurnEnd{next_data.messages.size(), next_data.tokens.size()});
            forget_checkpoints_after(s, w.common);
            for (Session::Checkpoint & c : w.fresh) {
                add_checkpoint(s, c.held, std::move(c.snapshot), false, c.held == w.compaction_mark);
            }
            w.fresh.clear();
            thin_checkpoints(s, held);
            enforce_checkpoint_budget(s);
            sync_snapshot_refs(s, next_data);
            next_data.usage.prompt_tokens += int64_t(prompt_tokens);
            next_data.usage.generation_tokens += int64_t(w.sampled.size());
            next_data.usage.cached_tokens += int64_t(cached_tokens);
            next_data.usage.reasoning_tokens += int64_t(reasoning_tokens);
            next_data.usage.requests += 1;
            next_data.updated_at = now_rfc3339();
            next_data.tier = Tier::vram;
            next_data.state.reset();   // a copy on disk is from before this turn
            store_.write_meta(next_data);
            if (s.on_disk) {
                store_.remove_state(s.data.id);
                s.on_disk = false;
            }
            etag = next_data.etag;
            s.data = std::move(next_data);
            s.busy = false;
            s.last_used = Clock::now();
        }

        const double total_ms = ms_between(w.queued_at, now);
        counters_.turns++;
        counters_.cancelled += reason == "cancelled";
        counters_.prompt_tokens += prompt_tokens;
        counters_.cached_tokens += cached_tokens;
        counters_.completion_tokens += w.sampled.size();
        counters_.decode_s += seconds_between(w.decode_started, now);
        if (w.source == StateSource::reused) counters_.reused++;
        else if (w.source == StateSource::moved) counters_.moved++;
        else counters_.reprefilled++;

        const Json usage{{"prompt_tokens", prompt_tokens},
                          {"generation_tokens", w.sampled.size()},
                          {"reasoning_tokens", reasoning_tokens},
                          {"total_tokens", prompt_tokens + w.sampled.size()},
                          {"cached_tokens", cached_tokens}};
        const Json diagnostics{{"state_source", name(w.source)},
                               {"cached_tokens", cached_tokens},
                               {"prefix_mismatch", w.prefix_mismatch},
                               {"stop_reason", reason},
                               {"malformed_tool_calls", malformed},
                               {"dropped_tool_calls", dropped},
                               {"unparsed", reply.unparsed},
                               {"prefix_cache", Json{{"hit", w.cache_loaded},
                                                      {"kind", w.cache_loaded ? Json(w.cache_whole ? "whole" : "rung") : Json(nullptr)},
                                                      {"tokens", w.cache_hit_tokens},
                                                      {"entry", w.cache_source ? Json(w.cache_source->id) : Json(nullptr)},
                                                      {"created", w.cache_created.empty() ? Json(nullptr) : Json(w.cache_created)},
                                                      {"load_ms", w.t_cache}}},
                               {"timings_ms", Json{{"queue", ms_between(w.queued_at, w.started_at)},
                                                    {"seat", w.t_seat},
                                                    {"snapshot", w.t_snapshot},
                                                    {"prefill", w.t_prefill},
                                                    {"generate", total_ms},
                                                    {"total", total_ms}}}};
        Json result{{"etag", etag},
                     {"message", reply_json},
                     {"usage", usage},
                     {"committed", r.commit},
                     {"tier", name(s.tier())},
                     {"kv_tokens", r.commit ? held : s.data.held},
                     {"context_tokens", s.data.context_tokens},
                     {"diagnostics", diagnostics}};
        log_line("turn id=" + r.request_id + " session=" + s.data.id + " state=" + name(w.source) + " prompt_tokens=" +
                 std::to_string(prompt_tokens) + " cached_tokens=" + std::to_string(cached_tokens) + " completion_tokens=" +
                 std::to_string(w.sampled.size()) + " finish=" + reason + " queue_ms=" + std::to_string(int64_t(ms_between(w.queued_at, w.started_at))) +
                 " seat_ms=" + std::to_string(int64_t(w.t_seat)) + " prefill_ms=" + std::to_string(int64_t(w.t_prefill - w.t_seat)) +
                 " decode_ms=" + std::to_string(int64_t(ms_between(w.decode_started, now))) + " active=" + std::to_string(active_.size()));
        {
            const std::scoped_lock lk(w.turn->mutex_);
            w.turn->result_ = std::move(result);
            w.turn->done_ = true;
            in_flight_--;
        }
        w.turn->cv_.notify_all();
    } catch (...) {
        w.fed = true;
        fail(wp, std::current_exception());
    }
}

// ---- the scheduler ---------------------------------------------------------------------------------

uint32_t Service::chunk(ContextId ctx) const { return cfg_.prefill_chunk > 0 ? cfg_.prefill_chunk : engine_.prefill_chunk(ctx); }

// The logits of the turn's context are fresh: take the next token.
void Service::after_feed(Work & w, bool logits) {
    Session & s = *w.s;
    if (w.phase == Work::Phase::prefill) {
        if (!logits) {
            return;
        }
        w.phase = Work::Phase::decode;
        w.decode_started = Clock::now();
        w.t_prefill = ms_between(w.queued_at, w.decode_started);
        w.sampler = engine_.create_sampler(w.prompt, w.turn->request().gen);
    }
    const GenParams & gen = w.turn->request().gen;
    const Token token = engine_.sample(s.ctx, w.sampler);
    w.has_pending = false;
    if (engine_.is_end(token)) {
        w.end = "stop";
        return;
    }
    w.sampled.push_back(token);
    {
        const std::scoped_lock lk(w.turn->mutex_);
        w.turn->sampled_.push_back(token);
    }
    w.turn->cv_.notify_all();
    // A stop string ends the turn when it appears in the answer: not in the thinking, not in a tool call.
    if (!gen.stop.empty() && w.prompt.parser) {
        const ParsedReply so_far = w.prompt.parser->parse(w.sampled, true);
        for (const std::string & stop : gen.stop) {
            if (!stop.empty() && so_far.content.find(stop) != std::string::npos) {
                w.stop_hit = true;
            }
        }
    }
    if (w.stop_hit || w.sampled.size() >= size_t(gen.max_tokens)) {
        w.end = w.stop_hit ? "stop" : "length";   // the last sampled token is not fed: it stays pending
        return;
    }
    w.pending = token;
    w.has_pending = true;
}

bool Service::round() {
    rounds_++;
    const auto now = Clock::now();
    const bool grace_over = stopping_.load() && now >= stop_at_;

    // 1. Waiting turns, in order: each one starts when its session is free and a place is.
    for (auto it = waiting_.begin(); it != waiting_.end();) {
        const WorkPtr w = *it;
        bool leaves = true;
        try {
            if (w->turn->cancelled() || grace_over) {
                counters_.cancelled++;
                throw cancelled_error();
            }
            if (seconds_between(w->queued_at, now) > cfg_.queue_timeout_s) {
                counters_.queue_timeouts++;
                throw ApiError(503, "overloaded", "the request waited " + std::to_string(int(cfg_.queue_timeout_s)) + " s for a place; retry later")
                    .retry_after(5);
            }
            if (active_.size() >= cfg_.max_active || start(*w) == StartOutcome::blocked) {
                leaves = false;
            } else {
                active_.push_back(w);
            }
        } catch (...) {
            fail(w, std::current_exception());
        }
        if (leaves) {
            it = waiting_.erase(it);
            queued_--;
        } else {
            ++it;
        }
    }

    // 2. Cancelled turns end: with what they have when they have sampled something, else without a reply.
    for (const WorkPtr & w : std::vector<WorkPtr>(active_)) {
        if (!w->turn->cancelled() && !grace_over) {
            continue;
        }
        std::erase(active_, w);
        if (w->phase == Work::Phase::decode && !w->sampled.empty()) {
            finish(w, "cancelled");
        } else {
            counters_.cancelled++;
            fail(w, std::make_exception_ptr(cancelled_error()));
        }
    }

    // 3. One evaluation: a token of every turn that is generating, and a chunk of a prompt. With an
    //    engine that evaluates one context at a time, one prompt per round takes its chunk: a long prompt
    //    delays the turns that generate by one chunk per token and not by its whole length. Among several
    //    prompts the one of the highest priority with the least left to process goes first (a short
    //    prompt does not wait behind a long one), unless another was passed over too often: prompt_order.h.
    struct Item {
        WorkPtr w;
        Feed feed;
    };
    std::vector<Item> items;
    std::vector<WorkPtr> prompts;
    Priority top = Priority::low;
    for (const WorkPtr & w : active_) {
        top = std::max(top, w->turn->request().priority);
    }
    for (const WorkPtr & w : active_) {
        // a turn of low priority takes every other round while a turn of higher priority is active
        if (w->turn->request().priority == Priority::low && top > Priority::low && rounds_ % 2 == 0) {
            continue;
        }
        if (w->phase == Work::Phase::prefill) {
            prompts.push_back(w);
        } else if (w->phase == Work::Phase::decode && w->has_pending) {
            items.push_back(Item{w, Feed{w->s->ctx, &w->pending, 1, true}});
        }
    }
    if (!prompts.empty()) {
        std::vector<PromptCandidate> candidates;
        for (const WorkPtr & w : prompts) {
            candidates.push_back(PromptCandidate{w->turn->request().priority, w->prompt.tokens.size() - w->next, w->skipped});
        }
        const size_t first = pick_prompt(candidates);
        for (size_t i = 0; i < prompts.size(); i++) {
            prompts[i]->skipped = (i == first || engine_.batches()) ? 0 : prompts[i]->skipped + 1;
        }
        const size_t count = engine_.batches() ? prompts.size() : 1;
        for (size_t i = 0; i < count; i++) {
            const WorkPtr & w = prompts[engine_.batches() ? i : first];
            size_t n = std::min<size_t>(chunk(w->s->ctx), w->prompt.tokens.size() - w->next);
            if (!w->marks.empty() && w->marks.front() < w->next + n) {
                n = w->marks.front() - w->next;   // the evaluation ends at the mark
            }
            if (!w->cache_marks.empty() && w->cache_marks.front() < w->next + n) {
                n = w->cache_marks.front() - w->next;
            }
            items.push_back(Item{w, Feed{w->s->ctx, w->prompt.tokens.data() + w->next, n, w->next + n == w->prompt.tokens.size()}});
        }
    }

    const auto evaluate = [&](std::span<const Item> group) {
        std::vector<Feed> feeds;
        size_t prompt_tokens = 0;
        bool decoding = false;
        for (const Item & item : group) {
            feeds.push_back(item.feed);
            item.w->fed = true;
            if (item.w->phase == Work::Phase::prefill) {
                prompt_tokens += item.feed.n;
            } else {
                decoding = true;
            }
        }
        const auto t0 = Clock::now();
        try {
            engine_.decode(feeds);
        } catch (...) {
            for (const Item & item : group) {
                std::erase(active_, item.w);
                fail(item.w, std::current_exception());
            }
            return;
        }
        const double dt = seconds_between(t0, Clock::now());
        counters_.evaluations++;
        counters_.prefill_tokens += prompt_tokens;
        if (decoding) {
            counters_.decode_wall_s += dt;
        } else {
            counters_.prefill_s += dt;
        }
        for (const Item & item : group) {
            Work & w = *item.w;
            try {
                if (w.phase == Work::Phase::prefill) {
                    w.next += item.feed.n;
                    if (!w.marks.empty() && w.marks.front() == w.next) {
                        w.marks.erase(w.marks.begin());
                        Session::Checkpoint c;
                        c.held = w.next;
                        c.snapshot = engine_.snapshot(w.s->ctx);
                        w.fresh.push_back(std::move(c));
                    }
                    if (!w.cache_marks.empty() && w.cache_marks.front() == w.next) {
                        w.cache_marks.erase(w.cache_marks.begin());
                        run_cache_mark(w);
                    }
                }
                after_feed(w, item.feed.logits);
                if (!w.end.empty()) {
                    std::erase(active_, item.w);
                    finish(item.w, w.end);
                }
            } catch (...) {
                std::erase(active_, item.w);
                fail(item.w, std::current_exception());
            }
        }
    };
    if (engine_.batches()) {
        if (!items.empty()) {
            evaluate(items);
        }
    } else {
        for (const Item & item : items) {
            evaluate(std::span<const Item>(&item, 1));
        }
    }
    return !waiting_.empty() || !active_.empty();
}

}   // namespace kv

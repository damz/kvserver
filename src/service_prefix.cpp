// service_prefix.cpp - the prefix cache in the lifecycle of a turn: where a prompt starts from, and where it
// stores what it computed. See prefix_cache.h for what an entry is.
#include "service.h"

#include <algorithm>
#include <cmath>

namespace kv {

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kBoundaryProbes = 32;

size_t common_prefix_length(const std::vector<Token> & a, const std::vector<Token> & b) {
    return size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
}

Message probe_message(Role role) {
    Message m;
    m.role = role;
    m.text = "x";
    m.raw = Json{{"role", name(role)}, {"content", "x"}};
    return m;
}

}   // namespace

// What every prompt with these options begins with: the part that is the same whichever message comes
// first. It is what two conversations with the same tools have in common, whatever their system text.
size_t Service::prefix_boundary(const PromptOptions & options, const std::string & key, const std::vector<Token> & prompt) {
    if (options.tools.empty()) {
        return 0;
    }
    auto it = boundary_probe_.find(key);
    if (it == boundary_probe_.end()) {
        if (boundary_probe_.size() >= kBoundaryProbes) {
            boundary_probe_.clear();
        }
        const std::vector<Token> as_system = engine_.render_prompt({probe_message(Role::system)}, options, false).tokens;
        const std::vector<Token> as_user = engine_.render_prompt({probe_message(Role::user)}, options, false).tokens;
        std::vector<Token> shared(as_system.begin(), as_system.begin() + std::ptrdiff_t(common_prefix_length(as_system, as_user)));
        it = boundary_probe_.emplace(key, std::move(shared)).first;
    }
    return common_prefix_length(it->second, prompt);
}

void Service::seat_from_cache(Work & w, const PromptOptions & options) {
    Session & s = *w.s;
    const std::vector<Token> & prompt = w.prompt.tokens;
    const uint32_t micro_batch = chunk(s.ctx);
    const size_t boundary = prefix_boundary(options, w.prompt_key, prompt);
    const auto t0 = Clock::now();
    std::optional<PrefixCache::Match> match = prefix_->find(prompt, micro_batch);
    if (match) {
        std::string why;
        bool ok = false;
        try {
            const std::shared_ptr<const std::vector<uint8_t>> state = prefix_->state_of(match->entry);
            ok = restore_into(s.ctx, *state, match->entry->boundary(), std::nullopt, why);
            if (ok && !match->whole) {
                const std::shared_ptr<const Snapshot> rung = prefix_->rung_snapshot(match->entry, match->held);
                ok = engine_.rollback(s.ctx, *rung, why) && engine_.context_holds(s.ctx, match->held);
            }
        } catch (const std::exception & e) {
            why = e.what();
        }
        if (ok) {
            w.fed = true;
            w.cache_loaded = true;
            w.cache_source = match->entry;
            w.cache_hit_tokens = match->held;
            w.cache_whole = match->whole;
            w.next = match->held;
            w.source = StateSource::moved;
            prefix_->use(match->entry);
            (match->whole ? prefix_->hits : prefix_->partial_hits)++;
            prefix_->tokens_saved += match->held;
        } else {
            log_line("session " + s.data.id + ": the prefix cache entry " + match->entry->id + " did not load (" + why + "); the prompt is processed from the start");
            engine_.clear(s.ctx);
            match.reset();
        }
    }
    if (!w.cache_loaded) {
        prefix_->misses++;
    }
    if (boundary >= prefix_->config().min_tokens && boundary > w.next && boundary < prompt.size()) {
        w.cache_boundary = boundary;
        w.cache_marks = prefix_->rung_positions(w.next, boundary);
        w.cache_marks.push_back(boundary);
        if (w.cache_loaded) {
            w.cache_rungs = prefix_->rungs_up_to(w.cache_source, w.next);
            if (w.cache_whole) {
                // the loaded boundary becomes a rung of the new, longer entry
                w.cache_rungs.push_back(PrefixCache::Rung{w.next, engine_.snapshot(s.ctx, true), 0, {}});
            }
        }
    }
    w.t_cache = std::round(std::chrono::duration<double, std::milli>(Clock::now() - t0).count() * 10.0) / 10.0;
}

// The context goes through a snapshot and back in place, so that its layout is the one of a restored state:
// what follows is then the same whether the prefix was computed here or loaded from the cache.
void Service::run_cache_mark(Work & w) {
    ContextId ctx = w.s->ctx;
    const size_t at = w.next;
    const uint32_t micro_batch = chunk(ctx);
    const std::shared_ptr<const Snapshot> snap = engine_.snapshot(ctx, true);
    std::string why;
    if (snap->held != at || !engine_.rollback(ctx, *snap, why) || !engine_.context_holds(ctx, at)) {
        throw std::runtime_error("the context did not survive the round trip of its snapshot at the end of the shared prefix (" + why + ")");
    }
    if (at < w.cache_boundary) {
        w.cache_rungs.push_back(PrefixCache::Rung{at, snap, 0, {}});
        return;
    }
    if (prefix_->contains(w.prompt.tokens, at, micro_batch)) {
        return;
    }
    std::vector<uint8_t> state = engine_.save_state(ctx);
    const std::optional<PrefixCache::EntryPtr> entry =
        prefix_->insert(std::vector<Token>(w.prompt.tokens.begin(), w.prompt.tokens.begin() + std::ptrdiff_t(at)), micro_batch, std::move(state),
                        std::move(w.cache_rungs));
    w.cache_rungs.clear();
    if (entry) {
        w.cache_created = (*entry)->id;
        log_line("prefix cache: entry " + (*entry)->id + " stored: " + std::to_string(at) + " tokens, " + std::to_string((*entry)->state_bytes) +
                 " bytes, " + std::to_string((*entry)->rungs.size()) + " rungs");
    } else {
        log_line("prefix cache: the prefix of " + std::to_string(at) + " tokens fits no budget");
    }
}

}   // namespace kv

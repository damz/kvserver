#include "fake_engine.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <map>

#include <unistd.h>

namespace kv {

namespace {

// Vocabulary: 0 = end of generation, 1..256 = one byte each (id - 1), 300.. = layout markers.
constexpr Token kEos = 0;
constexpr Token kMarkerBase = 300;

const std::array<const char *, 7> kMarkers = {"<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|end|>", "<|call|>", "<|answer|>"};
constexpr size_t kCall = 5;     // what follows is a tool call: {"name": ..., "arguments": {...}}
constexpr size_t kAnswer = 6;   // what precedes is thinking, what follows is the answer

size_t marker_at(std::string_view text, size_t pos) {
    for (size_t i = 0; i < kMarkers.size(); i++) {
        const std::string_view m = kMarkers[i];
        if (text.size() - pos >= m.size() && text.compare(pos, m.size(), m) == 0) {
            return i;
        }
    }
    return kMarkers.size();
}

const char * marker(Role role) {
    switch (role) {
        case Role::system: return kMarkers[0];
        case Role::user: return kMarkers[1];
        case Role::assistant: return kMarkers[2];
        case Role::tool: return kMarkers[3];
    }
    return "?";
}

// Like the template of the real model: the arguments of a call in the conversation have to be a JSON object.
void check_calls_render(const std::vector<Message> & messages) {
    for (const Message & m : messages) {
        for (const ToolCall & call : m.tool_calls.value_or(std::vector<ToolCall>{})) {
            if (!Json::parse(call.function.arguments, nullptr, false).is_object()) {
                throw EngineException(EngineError::engine, "the chat template could not be applied: Failed to parse tool call arguments as JSON");
            }
        }
    }
}

std::string render(const std::vector<Message> & messages, bool prompt, bool garble_replies = false) {
    check_calls_render(messages);
    std::string out;
    for (const Message & m : messages) {
        out += marker(m.role);
        out += "\n";
        out += m.text;
        if (m.tool_calls) {
            // a call is rendered as the model writes it
            for (const ToolCall & call : *m.tool_calls) {
                out += std::string(kMarkers[kCall]) + "{\"name\":\"" + call.function.name + "\",\"arguments\":" + call.function.arguments + "}";
            }
        }
        if (garble_replies && m.role == Role::assistant) {
            out += '?';   // test hook: not what the model sampled
        }
        out += kMarkers[4];
        out += "\n";
    }
    if (prompt) {
        out += kMarkers[2];
        out += "\n";
    }
    return out;
}

// Serialized state: magic, version, source n_ctx, n_tokens, pos_min, pos_max, the tokens, a SHA-256 of all of it.
constexpr size_t kHeaderBytes = 24;
constexpr size_t kDigestBytes = 32;
constexpr uint32_t kStateVersion = 1;

struct StateHeader {
    uint32_t n_ctx = 0;
    uint32_t n_tokens = 0;
    int32_t pos_min = -1;
    int32_t pos_max = -1;
};

void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        out.push_back(uint8_t(v >> (8 * i)));
    }
}

uint32_t get_u32(const std::vector<uint8_t> & in, size_t at) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        v |= uint32_t(in[at + size_t(i)]) << (8 * i);
    }
    return v;
}

// Parses and authenticates a state blob; nullopt when it is not one of ours.
std::optional<StateHeader> parse_state(const std::vector<uint8_t> & state) {
    if (state.size() < kHeaderBytes + kDigestBytes || std::memcmp(state.data(), "KFST", 4) != 0 ||
            get_u32(state, 4) != kStateVersion) {
        return std::nullopt;
    }
    StateHeader h;
    h.n_ctx = get_u32(state, 8);
    h.n_tokens = get_u32(state, 12);
    h.pos_min = int32_t(get_u32(state, 16));
    h.pos_max = int32_t(get_u32(state, 20));
    const size_t body = state.size() - kDigestBytes;
    if (body != kHeaderBytes + size_t(h.n_tokens) * 4) {
        return std::nullopt;
    }
    const Digest want = sha256(std::span<const uint8_t>(state).first(body));
    if (std::memcmp(want.data(), state.data() + body, kDigestBytes) != 0) {
        return std::nullopt;
    }
    return h;
}

}   // namespace

FakeEngine::FakeEngine(FakeEngineConfig config) : cfg_(config) {}

std::vector<Token> FakeEngine::tokenize(std::string_view text) {
    std::vector<Token> out;
    size_t i = 0;
    while (i < text.size()) {
        const size_t m = marker_at(text, i);
        if (m < kMarkers.size()) {
            out.push_back(Token(kMarkerBase + m));
            i += std::string_view(kMarkers[m]).size();
        } else {
            out.push_back(Token(uint8_t(text[i])) + 1);
            i += 1;
        }
    }
    return out;
}

std::string FakeEngine::detokenize(const std::vector<Token> & tokens) {
    std::string out;
    for (const Token t : tokens) {
        if (t >= 1 && t <= 256) {
            out += char(uint8_t(t - 1));
        } else if (t >= kMarkerBase && t < kMarkerBase + int32_t(kMarkers.size())) {
            out += kMarkers[size_t(t - kMarkerBase)];
        }
    }
    return out;
}

std::vector<ContextId> FakeEngine::live_ids() const {
    std::vector<ContextId> ids;
    for (const auto & [id, ctx] : contexts_) {
        ids.push_back(id);
    }
    return ids;
}

std::string FakeEngine::tag() const { return "fake-v1"; }

uint32_t FakeEngine::max_context_tokens() const { return cfg_.max_context_tokens; }

uint32_t FakeEngine::closing_headroom() const { return 4; }

namespace {

// What a prompt decides about the reply: carried from the rendering to the sampler.
struct FakeConstraint {
    std::string forced;   // the reply is this text; empty: the words
    bool no_thinking = false;   // the effort of the prompt is "none"
};

class FakeParser final : public ReplyParser {
public:
    explicit FakeParser(bool channels) : channels_(channels) {}

    // The reply: thinking, the answer marker, the answer, then one segment per tool call, each
    // `<|call|>{"name":"N","arguments":ARGS}`. A segment that is not complete yet gives the name once it
    // is written and the arguments written so far.
    ParsedReply parse(const std::vector<Token> & sampled, bool partial) const override {
        static const std::string kCallMarker = kMarkers[kCall];
        static const std::string kOpen = "{\"name\":\"";
        static const std::string kArguments = "\",\"arguments\":";
        ParsedReply reply;
        std::string text = FakeEngine::detokenize(sampled);
        const size_t first_call = text.find(kCallMarker);
        for (size_t at = first_call; at != std::string::npos;) {
            const size_t next = text.find(kCallMarker, at + kCallMarker.size());
            const std::string segment = text.substr(at + kCallMarker.size(), next == std::string::npos ? next : next - at - kCallMarker.size());
            const bool last = next == std::string::npos;
            const size_t name_end = segment.find(kArguments);
            if (segment.starts_with(kOpen) && name_end != std::string::npos) {
                std::string arguments = segment.substr(name_end + kArguments.size());
                // the brace that closes the call is not part of the arguments; while more may follow, a
                // closing brace at the end is held back, as it may be that one
                if (!arguments.empty() && arguments.back() == '}') {
                    arguments.pop_back();
                }
                reply.tool_calls.push_back(ToolCall{"", "function", {segment.substr(kOpen.size(), name_end - kOpen.size()), arguments}});
            } else if (!(partial && last)) {
                reply.unparsed = true;   // a call marker that no call follows
            }
            at = next;
        }
        if (first_call != std::string::npos) {
            text.resize(first_call);
        }
        const size_t answer = text.find(kMarkers[kAnswer]);
        if (answer != std::string::npos) {
            reply.reasoning = text.substr(0, answer);
            reply.content = text.substr(answer + std::string_view(kMarkers[kAnswer]).size());
        } else if (channels_ && partial && first_call == std::string::npos) {
            reply.reasoning = text;   // the thinking comes first; the marker of the answer is still to come
        } else {
            reply.content = text;
        }
        return reply;
    }

    // the tokens before the marker of the answer
    size_t reasoning_tokens(const std::vector<Token> & sampled) const override {
        const auto marker = std::find(sampled.begin(), sampled.end(), Token(kMarkerBase + kAnswer));
        return marker == sampled.end() ? 0 : size_t(marker - sampled.begin());
    }

private:
    bool channels_;
};

std::string tools_header(const PromptOptions & options) {
    if (options.tools.empty()) {
        return {};
    }
    std::string out = std::string(kMarkers[0]) + "\ntools:";
    for (const Json & tool : options.tools) {
        out += " " + (tool.is_object() && tool.contains("name") && tool.at("name").is_string() ? tool.at("name").get<std::string>() : "?");
    }
    return out + kMarkers[4] + "\n";
}

// The fake layout writes the thinking effort as a system line before the conversation, like the tools.
// "high" is its default: it writes nothing for it.
std::string effort_header(const PromptOptions & options) {
    if (options.effort.empty() || options.effort == "high") {
        return {};
    }
    return std::string(kMarkers[0]) + "\neffort: " + options.effort + kMarkers[4] + "\n";
}

std::string options_header(const PromptOptions & options) { return tools_header(options) + effort_header(options); }

}   // namespace

// The script of the fake model, read from the last user message when the request has tools:
//   "CALL <name> <json>"           the reply is that call; several, separated by " ; ", are several calls
//   "BADCALL <name>"               a call whose arguments are not JSON
//   "SAY <text> CALL <name> <json>" an answer, then the call
Prompt FakeEngine::prompt_of(std::vector<Token> tokens, const std::vector<Message> & messages, const PromptOptions & options) const {
    Prompt prompt;
    prompt.tokens = std::move(tokens);
    prompt.parser = std::make_shared<FakeParser>(cfg_.channels);
    auto constraint = std::make_shared<FakeConstraint>();
    constraint->no_thinking = options.effort == "none";
    if (!options.tools.empty() && options.tool_choice != "none" && !messages.empty() && messages.back().role == Role::user) {
        std::string script = messages.back().text;
        std::string said;
        if (script.starts_with("SAY ")) {
            const size_t call = script.find(" CALL ");
            said = script.substr(4, call == std::string::npos ? call : call - 4);
            script = call == std::string::npos ? std::string() : script.substr(call + 1);
        }
        std::string calls;
        size_t count = 0;
        while (script.starts_with("CALL ") || script.starts_with("BADCALL ")) {
            const bool bad = script.starts_with("BADCALL ");
            const size_t end = script.find(" ; ");
            const std::string one = script.substr(bad ? 8 : 5, end == std::string::npos ? end : end - (bad ? 8 : 5));
            const size_t space = one.find(' ');
            const std::string name = one.substr(0, space);
            const Json arguments = space == std::string::npos ? Json::object() : Json::parse(one.substr(space + 1), nullptr, false);
            calls += std::string(kMarkers[kCall]) + "{\"name\":\"" + name + "\",\"arguments\":" +
                     (bad || arguments.is_discarded() ? std::string("{\"broken\": ") : arguments.dump()) + "}";
            count++;
            script = end == std::string::npos ? std::string() : script.substr(end + 3);
            if (!options.parallel_tool_calls) {
                break;
            }
        }
        if (count > 0) {
            constraint->forced = said + calls;
        }
    }
    prompt.constraint = constraint;
    return prompt;
}

Prompt FakeEngine::render_prompt(const std::vector<Message> & messages, const PromptOptions & options, bool generate) {
    const bool garble = garble_;
    garble_ = false;
    return prompt_of(tokenize(options_header(options) + render(messages, generate, garble)), messages, options);
}

std::optional<Prompt> FakeEngine::continue_prompt(const std::vector<Message> & messages, size_t last_reply, const std::vector<Token> & prefix,
                                                  const PromptOptions & options, bool generate) {
    if (lose_reply_) {
        lose_reply_ = false;
        return std::nullopt;
    }
    if (last_reply >= messages.size()) {
        return std::nullopt;
    }
    check_calls_render(messages);
    // what the layout renders after a finished message: its end marker (what the prefix does not end with
    // already), the later messages, the prompt
    std::vector<Token> out = prefix;
    const std::vector<Token> closing = tokenize(std::string(kMarkers[4]) + "\n");
    size_t emitted = std::min(out.size(), closing.size());
    while (emitted > 0 && !std::equal(closing.begin(), closing.begin() + std::ptrdiff_t(emitted), out.end() - std::ptrdiff_t(emitted))) {
        emitted--;
    }
    out.insert(out.end(), closing.begin() + std::ptrdiff_t(emitted), closing.end());
    std::string tail;
    for (size_t i = last_reply + 1; i < messages.size(); i++) {
        tail += marker(messages[i].role);
        tail += "\n";
        tail += messages[i].text;
        tail += kMarkers[4];
        tail += "\n";
    }
    if (generate) {
        tail += kMarkers[2];
        tail += "\n";
    }
    const std::vector<Token> tail_tokens = tokenize(tail);
    out.insert(out.end(), tail_tokens.begin(), tail_tokens.end());
    return prompt_of(std::move(out), messages, options);
}

// What the fake layout renders for the options: the headers of the tools and of the thinking effort.
std::string FakeEngine::prompt_key(const PromptOptions & options) {
    const std::string header = options_header(options);
    return header.empty() ? std::string() : to_hex(sha256(std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(header.data()), header.size())));
}

bool FakeEngine::is_end(Token token) const { return token == kEos; }


MemoryPicture FakeEngine::memory_picture() {
    MemoryPicture p;
    p.known = true;
    p.available = cfg_.vram_bytes - used_;
    p.fixed = cfg_.fixed_bytes;
    p.per_token = cfg_.bytes_per_token;
    return p;
}

size_t FakeEngine::cost(uint32_t n_ctx) const {
    return cfg_.fixed_bytes + cfg_.bytes_per_token * n_ctx;
}

size_t FakeEngine::context_bytes(ContextId ctx) { return cost(at(ctx).n_ctx); }

uint32_t FakeEngine::prefill_chunk(ContextId ctx) {
    return cfg_.depth_micro_batch ? micro_batch_for(at(ctx).n_ctx, cfg_.prefill_chunk) : cfg_.prefill_chunk;
}

ContextId FakeEngine::create_context(uint32_t n_ctx) {
    if (n_ctx > cfg_.max_context_tokens) {
        throw EngineException(EngineError::engine, "fake: context larger than the engine allows");
    }
    const size_t bytes = cost(n_ctx);
    if (used_ + bytes > cfg_.vram_bytes) {
        throw EngineException(EngineError::no_memory, "fake: not enough emulated VRAM");
    }
    const ContextId id = next_id_++;
    contexts_[id].n_ctx = n_ctx;
    used_ += bytes;
    peak_used_ = std::max(peak_used_, used_);
    return id;
}

void FakeEngine::free_context(ContextId ctx) {
    auto it = contexts_.find(ctx);
    if (it == contexts_.end()) {
        throw EngineException(EngineError::engine, "fake: free of an unknown context");
    }
    used_ -= cost(it->second.n_ctx);
    contexts_.erase(it);
}

uint32_t FakeEngine::context_capacity(ContextId ctx) { return at(ctx).n_ctx; }

FakeEngine::Ctx & FakeEngine::at(ContextId ctx) {
    const auto it = contexts_.find(ctx);
    if (it == contexts_.end()) {
        throw EngineException(EngineError::engine, "fake: unknown context");
    }
    return it->second;
}

void FakeEngine::prefill(ContextId ctx, const std::vector<Token> & tokens) {
    Ctx & c = at(ctx);
    if (tokens.size() + closing_headroom() > c.n_ctx) {
        throw EngineException(EngineError::engine, "fake: prefill does not fit into the context");
    }
    if (cfg_.debug_feed) {
        log_line("eval prefill ctx=" + std::to_string(ctx) + " n_ctx=" + std::to_string(c.n_ctx) + " tokens=" + std::to_string(tokens.size()) +
                 " from position 0: " + feed_list(tokens.data(), tokens.size(), 0));
    }
    c.tokens = tokens;
    c.logits = !tokens.empty();
}

std::vector<uint8_t> FakeEngine::save_state(ContextId ctx) {
    const Ctx & c = at(ctx);
    std::vector<uint8_t> out;
    out.reserve(kHeaderBytes + c.tokens.size() * 4 + kDigestBytes);
    out.insert(out.end(), {'K', 'F', 'S', 'T'});
    put_u32(out, kStateVersion);
    put_u32(out, c.n_ctx);
    put_u32(out, c.tokens.size() + (cfg_.corrupt_states ? 1 : 0));
    put_u32(out, c.tokens.empty() ? uint32_t(-1) : 0);
    put_u32(out, c.tokens.empty() ? uint32_t(-1) : uint32_t(c.tokens.size() - 1));
    for (const Token t : c.tokens) {
        put_u32(out, uint32_t(t));
    }
    const Digest d = sha256(out);
    out.insert(out.end(), d.begin(), d.end());
    return out;
}

bool FakeEngine::state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) {
    const auto h = parse_state(state);
    if (!h) {
        why = "not a well-formed fake state";
        return false;
    }
    if (h->n_tokens != n_tokens) {
        why = "the state holds " + std::to_string(h->n_tokens) + " tokens, the session has " + std::to_string(n_tokens);
        return false;
    }
    if (n_tokens > 0 && (h->pos_min != 0 || h->pos_max != int32_t(n_tokens) - 1)) {
        why = "positions " + std::to_string(h->pos_min) + ".." + std::to_string(h->pos_max) + " do not cover the sequence";
        return false;
    }
    return true;
}

bool FakeEngine::load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) {
    Ctx & c = at(ctx);
    const auto h = parse_state(state);
    if (!h) {
        why = "not a well-formed fake state";
        return false;
    }
    if (h->n_ctx > c.n_ctx) {
        why = "the state was made in a larger context";
        return false;
    }
    c.tokens.clear();
    for (size_t i = 0; i < h->n_tokens; i++) {
        c.tokens.push_back(Token(get_u32(state, kHeaderBytes + 4 * i)));
    }
    if (cfg_.verify_state) {
        const std::vector<uint8_t> back = save_state(ctx);
        log_line("restore ctx=" + std::to_string(ctx) + ": set " + std::to_string(state.size()) + " bytes, read back: " +
                 (back == state ? "byte-identical" : "NOT byte-identical") + "; the sequence now holds " + std::to_string(c.tokens.size()) + " tokens");
    }
    return true;
}

// Snapshot: "KFSN", the tokens held, the SHA-256 of those tokens (what the full-attention cells of the
// context must still be when it is rolled back), then padding.
std::shared_ptr<const Snapshot> FakeEngine::snapshot(ContextId ctx, bool host) {
    Ctx & c = at(ctx);
    auto snap = std::make_shared<Snapshot>();
    snap->held = c.tokens.size();
    std::vector<uint8_t> prefix;
    for (const Token t : c.tokens) {
        put_u32(prefix, uint32_t(t));
    }
    const Digest d = sha256(prefix);
    snap->data.insert(snap->data.end(), {'K', 'F', 'S', 'N'});
    put_u32(snap->data, uint32_t(c.tokens.size()));
    snap->data.insert(snap->data.end(), d.begin(), d.end());
    snap->data.resize(snap->data.size() + cfg_.snapshot_pad_bytes, 0);
    if (cfg_.snapshot_device) {
        c.device_id = next_device_id_++;
        c.device_data = snap->data;
        snap->device_id = c.device_id;
        if (!host) {
            snap->data.clear();
        }
    }
    snapshots_taken_++;
    return snap;
}

bool FakeEngine::rollback(ContextId ctx, const Snapshot & snap, std::string & why) {
    Ctx & c = at(ctx);
    c.logits = false;
    if (break_rollback_) {
        break_rollback_ = false;
        c.tokens.clear();
        why = "test hook: the snapshot did not load";
        return false;
    }
    const bool on_device = snap.device_id != 0 && snap.device_id == c.device_id;
    const std::vector<uint8_t> & data = on_device ? c.device_data : snap.data;
    if (data.empty()) {
        why = "the snapshot has no host copy and its device copy was replaced by a newer snapshot";
        return false;
    }
    if (data.size() < 40 || std::memcmp(data.data(), "KFSN", 4) != 0 || get_u32(data, 4) != snap.held) {
        why = "not a well-formed fake snapshot";
        return false;
    }
    if (c.tokens.size() < snap.held) {
        why = "the context holds " + std::to_string(c.tokens.size()) + " tokens, the snapshot is of " + std::to_string(snap.held);
        return false;
    }
    std::vector<uint8_t> prefix;
    for (size_t i = 0; i < snap.held; i++) {
        put_u32(prefix, uint32_t(c.tokens[i]));
    }
    const Digest d = sha256(prefix);
    if (std::memcmp(d.data(), data.data() + 8, 32) != 0) {
        why = "the cells of the context differ from the ones the snapshot was taken over";
        return false;
    }
    c.tokens.resize(snap.held);
    rollbacks_++;
    device_rollbacks_ += on_device;
    return true;
}

bool FakeEngine::reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) {
    full_reloads_++;
    at(ctx).tokens.clear();
    if (break_reload_) {
        break_reload_ = false;
        why = "test hook: the state did not load back into the emptied context";
        return false;
    }
    return load_state(ctx, state, why);
}

bool FakeEngine::context_holds(ContextId ctx, size_t n_tokens) { return at(ctx).tokens.size() == n_tokens; }

size_t FakeEngine::held(ContextId ctx) { return at(ctx).tokens.size(); }

void FakeEngine::clear(ContextId ctx) {
    Ctx & c = at(ctx);
    c.tokens.clear();
    c.logits = false;
}

void FakeEngine::decode(std::span<const Feed> feeds) {
    evaluations_++;
    if (cfg_.step_us > 0) {
        usleep(cfg_.step_us);
    }
    for (const Feed & feed : feeds) {
        Ctx & c = at(feed.ctx);
        if (c.tokens.size() + feed.n + closing_headroom() > c.n_ctx) {
            throw EngineException(EngineError::engine, "fake: the tokens do not fit into the context");
        }
        if (cfg_.debug_feed && feed.n > 1) {
            log_line("eval ctx=" + std::to_string(feed.ctx) + " n_ctx=" + std::to_string(c.n_ctx) + " pos_max_before=" +
                     std::to_string(int64_t(c.tokens.size()) - 1) + " state_bytes=" + std::to_string(c.tokens.empty() ? 0 : save_state(feed.ctx).size()) +
                     " new_tokens=" + std::to_string(feed.n) + ": " + feed_list(feed.tokens, feed.n, int64_t(c.tokens.size())));
        }
        c.tokens.insert(c.tokens.end(), feed.tokens, feed.tokens + feed.n);
        c.logits = feed.logits;
    }
}

SamplerId FakeEngine::create_sampler(const Prompt & prompt, const GenParams & params) {
    Sampler s;
    s.params = params;
    if (prompt.constraint) {
        const auto constraint = std::static_pointer_cast<const FakeConstraint>(prompt.constraint);
        s.forced = constraint->forced;
        if (constraint->no_thinking) {
            s.params.thinking_budget = 0;
        }
    }
    const SamplerId id = next_sampler_++;
    samplers_.emplace(id, std::move(s));
    return id;
}

void FakeEngine::free_sampler(SamplerId sampler) {
    if (samplers_.erase(sampler) != 1) {
        throw EngineException(EngineError::engine, "fake: free of an unknown sampler");
    }
}

Token FakeEngine::sample(ContextId ctx, SamplerId sampler) {
    Ctx & c = at(ctx);
    const auto it = samplers_.find(sampler);
    if (it == samplers_.end()) {
        throw EngineException(EngineError::engine, "fake: unknown sampler");
    }
    if (!c.logits) {
        throw EngineException(EngineError::engine, "fake: the context has no logits to sample from");
    }
    c.logits = false;
    Sampler & s = it->second;
    if (!s.planned) {
        s.plan = plan(c, s);
        s.planned = true;
    }
    return s.next < s.plan.size() ? s.plan[s.next++] : kEos;
}

// The whole reply, decided when its first token is sampled: a function of the sequence the context
// holds at that moment (the prompt) and of the sampling parameters.
std::vector<Token> FakeEngine::plan(const Ctx & c, const Sampler & s) const {
    if (!s.forced.empty()) {
        return tokenize(s.forced);
    }
    const GenParams & params = s.params;
    Sha256 h;
    h.update("kv-fake-generation-v1");
    std::vector<uint8_t> bytes;
    const auto put32 = [&bytes](uint32_t v) {
        for (int i = 0; i < 4; i++) {
            bytes.push_back(uint8_t(v >> (8 * i)));
        }
    };
    for (const Token t : c.tokens) {
        put32(uint32_t(t));
    }
    put32(uint32_t(params.max_tokens));
    put32(uint32_t(params.seed.value_or(0)));
    const uint64_t temp_bits = std::bit_cast<uint64_t>(params.temperature);
    put32(uint32_t(temp_bits >> 32));
    put32(uint32_t(temp_bits));
    h.update(bytes);
    const Digest d = h.digest();
    uint64_t x = 0;
    for (size_t i = 0; i < 8; i++) {
        x = (x << 8) | d[i];
    }
    const auto next = [&x]() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        return x * 0x2545F4914F6CDD1Dull;
    };
    // At most `max_tokens` tokens (one byte is one token here): words are appended while they fit.
    const size_t budget = size_t(params.max_tokens) >= 5 ? size_t(params.max_tokens) - size_t(next() % std::min<size_t>(size_t(params.max_tokens), 5))
                                                         : size_t(params.max_tokens);
    static constexpr std::array<const char *, 16> kWords = {"alpha", "bravo",  "charlie", "delta",  "echo",   "foxtrot", "golf",
                                                             "hotel", "india",   "juliet",  "kilo",   "lima",   "mike",    "november",
                                                             "oscar", "papa"};
    std::string text;
    while (true) {
        const char * word = kWords[next() % kWords.size()];
        const size_t added = std::strlen(word) + (text.empty() ? 0 : 1);
        if (text.size() + added > budget) {
            break;
        }
        if (!text.empty()) {
            text += ' ';
        }
        text += word;
    }
    if (text.empty()) {   // a budget shorter than the first word
        text.assign(budget, char('a' + next() % 26));
    }
    std::vector<Token> out = tokenize(text);
    if (cfg_.channels) {
        // the thinking is the first half of the words (none when the reply is a single word): the space
        // between the halves becomes the marker of the answer
        const size_t half = size_t(std::count(text.begin(), text.end(), ' ')) / 2;
        size_t spaces = 0;
        for (size_t i = 0; i < text.size(); i++) {
            if (text[i] == ' ' && spaces++ == half) {
                out[i] = Token(kMarkerBase + kAnswer);
                // the thinking is the tokens before the marker: at most the budget of them is written
                if (params.thinking_budget && size_t(*params.thinking_budget) < i) {
                    out.erase(out.begin() + *params.thinking_budget, out.begin() + std::ptrdiff_t(i));
                }
                break;
            }
        }
    }
    return out;
}

}   // namespace kv

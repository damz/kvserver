#include "fake_engine.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <map>

namespace kv {

namespace {

// Vocabulary: 0 = end of generation, 1..256 = one byte each (id - 1), 300.. = layout markers.
constexpr Token kEos = 0;
constexpr Token kMarkerBase = 300;

const std::array<const char *, 5> kMarkers = {"<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|end|>"};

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

std::string render(const std::vector<Message> & messages, bool prompt, bool garble_replies = false) {
    std::string out;
    for (const Message & m : messages) {
        out += marker(m.role);
        out += "\n";
        out += m.text;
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

std::vector<Token> FakeEngine::render_prompt(const std::vector<Message> & messages) {
    const bool garble = garble_;
    garble_ = false;
    return tokenize(render(messages, true, garble));
}

std::optional<std::vector<Token>> FakeEngine::continue_prompt(const std::vector<Message> & messages, size_t last_reply,
                                                               const std::vector<Token> & prefix) {
    if (lose_reply_) {
        lose_reply_ = false;
        return std::nullopt;
    }
    if (last_reply >= messages.size()) {
        return std::nullopt;
    }
    // what the layout renders after a finished assistant message: its end marker, the later messages, the prompt
    std::string tail = std::string(kMarkers[4]) + "\n";
    for (size_t i = last_reply + 1; i < messages.size(); i++) {
        tail += marker(messages[i].role);
        tail += "\n";
        tail += messages[i].text;
        tail += kMarkers[4];
        tail += "\n";
    }
    tail += kMarkers[2];
    tail += "\n";
    std::vector<Token> out = prefix;
    const std::vector<Token> tail_tokens = tokenize(tail);
    out.insert(out.end(), tail_tokens.begin(), tail_tokens.end());
    return out;
}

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

bool FakeEngine::reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) {
    at(ctx).tokens.clear();
    if (break_reload_) {
        break_reload_ = false;
        why = "test hook: the state did not load back into the emptied context";
        return false;
    }
    return load_state(ctx, state, why);
}

bool FakeEngine::context_holds(ContextId ctx, size_t n_tokens) { return at(ctx).tokens.size() == n_tokens; }

Generation FakeEngine::continue_generation(ContextId ctx, const std::vector<Token> & new_tokens, const GenParams & params) {
    Ctx & c = at(ctx);
    if (c.tokens.size() + new_tokens.size() + size_t(params.max_tokens) + closing_headroom() > c.n_ctx) {
        throw EngineException(EngineError::engine, "fake: the request does not fit into the context");
    }
    if (cfg_.debug_feed) {
        log_line("eval ctx=" + std::to_string(ctx) + " n_ctx=" + std::to_string(c.n_ctx) + " pos_max_before=" + std::to_string(int64_t(c.tokens.size()) - 1) +
                 " state_bytes=" + std::to_string(c.tokens.empty() ? 0 : save_state(ctx).size()) + " new_tokens=" + std::to_string(new_tokens.size()) +
                 ": " + feed_list(new_tokens.data(), new_tokens.size(), int64_t(c.tokens.size())));
    }
    c.tokens.insert(c.tokens.end(), new_tokens.begin(), new_tokens.end());

    // Deterministic: a function of the whole sequence and of the sampling parameters.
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
    // The count is a function of the sequence and the parameters, so the same conversation always
    // gives the same reply.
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
    Generation g;
    g.text = text;
    g.tokens = tokenize(text);
    if (cfg_.channels) {
        // the thinking is the first half of the words (none when the reply is a single word)
        const size_t half = std::count(text.begin(), text.end(), ' ') / 2;
        size_t spaces = 0;
        size_t cut = std::string::npos;
        for (size_t i = 0; i < text.size() && cut == std::string::npos; i++) {
            spaces += text[i] == ' ';
            cut = spaces > half ? i + 1 : std::string::npos;
        }
        if (cut != std::string::npos) {
            g.reasoning = text.substr(0, cut - 1);
            g.content = text.substr(cut);
        } else {
            g.content = text;
        }
    } else {
        g.content = text;
    }
    g.stopped_at_limit = budget == size_t(params.max_tokens);
    // the last sampled token stays pending: the context holds everything but it
    const size_t fed = g.stopped_at_limit && !g.tokens.empty() ? g.tokens.size() - 1 : g.tokens.size();
    c.tokens.insert(c.tokens.end(), g.tokens.begin(), g.tokens.begin() + std::ptrdiff_t(fed));
    g.held = c.tokens.size();
    return g;
}

}   // namespace kv

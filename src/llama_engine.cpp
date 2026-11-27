// llama_engine.cpp - the real engine on libllama. The model is loaded once and shared. By default every
// session gets its own context with a single sequence (id 0, n_seq_max = 1), and the contexts are
// evaluated one after the other: a sequence decoded that way is bit-identical to one decoded alone
// (results/agent-store-test.md, section 4). With `batching`, one context holds one sequence per live
// session and one evaluation serves all of them: more tokens per second in total, and logits that
// depend on what shares the batch.
//
// Settings that matter for this model (the library defaults are wrong, see the same report):
//   swa_full = false    a full-size sliding-window cache costs four times the VRAM
//   kv_unified = false  a unified pool with a second sequence changes the attention mask rows
//   n_seq_max = 1       a state only loads into a context with the same number of KV streams
//   n_ubatch small      the compute buffers, not the KV cache, dominate the VRAM of a context
//
// The conversation is rendered with the model's own template through the Jinja engine of the tree
// (libllama-common): llama_chat_apply_template() of libllama cannot apply it (it only knows a fixed
// list of templates and answers -1 for this one).
#include "llama_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "common/chat.h"
#include "common/sampling.h"
#include "ggml-cuda.h"
#include "llama.h"
#include "reply_split.h"
#include "state_layout.h"
#include "util.h"

namespace kv {

namespace {

// Handles of the library. The deleters are stateless functors, so that these pointers are default
// constructible (a function pointer as deleter would not be).
struct FreeModel {
    void operator()(llama_model * m) const { llama_model_free(m); }
};
struct FreeContext {
    void operator()(llama_context * c) const { llama_free(c); }
};
struct FreeBatch {
    void operator()(llama_batch_ext * b) const { llama_batch_ext_free(b); }
};
struct FreeSampler {
    void operator()(llama_sampler * s) const { llama_sampler_free(s); }
};
using ModelPtr = std::unique_ptr<llama_model, FreeModel>;
using ContextPtr = std::unique_ptr<llama_context, FreeContext>;
using BatchPtr = std::unique_ptr<llama_batch_ext, FreeBatch>;
using SamplerPtr = std::unique_ptr<llama_sampler, FreeSampler>;

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The library logs to stderr. The last lines are also kept, to tell "out of memory" from any other
// failure when a context cannot be created.
class LogCapture {
public:
    static void install() { llama_log_set(&LogCapture::callback, nullptr); }

    static bool mentions_memory() {
        const std::scoped_lock lk(mutex());
        for (const std::string & line : lines()) {
            if (line.find("out of memory") != std::string::npos || line.find("failed to allocate") != std::string::npos ||
                line.find("MemoryAllocation") != std::string::npos || line.find("alloc") != std::string::npos) {
                return true;
            }
        }
        return false;
    }

private:
    static void callback(ggml_log_level, const char * text, void *) {
        const std::scoped_lock lk(mutex());
        std::string & pending = partial();
        pending += text;
        size_t start = 0;
        while (true) {
            const size_t end = pending.find('\n', start);
            if (end == std::string::npos) {
                break;
            }
            push(pending.substr(start, end - start));
            start = end + 1;
        }
        pending.erase(0, start);
    }
    static void push(std::string line) {
        auto & all = lines();
        all.push_back(std::move(line));
        while (all.size() > kLines) {
            all.pop_front();
        }
    }
    static std::mutex & mutex() { static std::mutex m; return m; }
    static std::deque<std::string> & lines() { static std::deque<std::string> l; return l; }
    static std::string & partial() { static std::string p; return p; }
    static constexpr size_t kLines = 40;
};

std::string basename_of(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

}   // namespace

// What a prompt leaves for the sampler: the grammar of its tools or of its response format.
struct LlamaConstraint {
    std::shared_ptr<const common_chat_session> session;
};

class LlamaEngine final : public Engine {
public:
    explicit LlamaEngine(const LlamaEngineConfig & config);
    ~LlamaEngine() override;

    std::string tag() const override { return tag_; }
    uint32_t max_context_tokens() const override { return cfg_.batching ? cfg_.slot_context_tokens : cfg_.max_context_tokens; }
    uint32_t closing_headroom() const override { return 16; }
    Prompt render_prompt(const std::vector<Message> & messages, const PromptOptions & options, bool generate) override;
    std::optional<Prompt> continue_prompt(const std::vector<Message> & messages, size_t last_reply, const std::vector<Token> & prefix,
                                          const PromptOptions & options, bool generate) override;
    std::string prompt_key(const PromptOptions & options) override;
    bool is_end(Token token) const override { return llama_vocab_is_eog(vocab_, token); }
    bool thinking_budget_supported() const override { return thinking_.known(); }
    uint32_t prefill_chunk(ContextId ctx) override { return at(ctx).n_ubatch; }
    bool batches() const override { return cfg_.batching; }

    MemoryPicture memory_picture() override;
    size_t context_bytes(ContextId ctx) override { return at(ctx).bytes; }
    ContextId create_context(uint32_t n_ctx) override;
    void free_context(ContextId ctx) override;
    uint32_t context_capacity(ContextId ctx) override { return at(ctx).n_ctx; }
    uint32_t capacity_for(uint32_t n_ctx) const override { return cfg_.batching ? cfg_.slot_context_tokens : n_ctx; }

    void clear(ContextId ctx) override;
    void prefill(ContextId ctx, const std::vector<Token> & tokens) override;
    std::vector<uint8_t> save_state(ContextId ctx) override;
    bool state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) override;
    bool load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) override;
    bool context_holds(ContextId ctx, size_t n_tokens) override { return held(ctx) == n_tokens; }
    size_t held(ContextId ctx) override;
    bool reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) override;
    std::shared_ptr<const Snapshot> snapshot(ContextId ctx, bool host = true) override;
    bool rollback(ContextId ctx, const Snapshot & snap, std::string & why) override;

    void decode(std::span<const Feed> feeds) override;
    SamplerId create_sampler(const Prompt & prompt, const GenParams & params) override;
    void free_sampler(SamplerId sampler) override;
    Token sample(ContextId ctx, SamplerId sampler) override;

private:
    // A session's place in the model: a context of its own, or one sequence of the shared context.
    struct Ctx {
        ContextPtr own;                 // null with --batching on
        BatchPtr batch;                 // of `own`
        llama_context * ll = nullptr;   // `own`, or the shared context
        llama_seq_id seq = 0;
        uint32_t n_ctx = 0;
        uint32_t n_ubatch = 0;          // micro_batch_for(the capacity of the llama context)
        size_t bytes = 0;               // VRAM the context took on the device where it cost the most; 1 for a slot
        int32_t logits = -1;            // batch index of the logits of the last evaluation that asked for them
        bool has_logits = false;
        uint64_t device_id = 0;                 // the snapshot whose device copy the library holds for this sequence
        std::vector<uint8_t> device_handle;     // what the library gave back for it
    };
    // what a context costs on one device: a fixed part and a part per token of capacity, fitted
    // through two contexts of different sizes
    struct Cost {
        std::optional<std::pair<uint32_t, size_t>> low;    // (n_ctx, bytes), the smaller size seen
        std::optional<std::pair<uint32_t, size_t>> high;   // the larger size seen
        size_t fixed = 0;
        size_t per_token = 0;
    };
    struct Sampler {
        common_sampler_ptr chain;
        bool first = true;   // the next sample() is the first of its generation
        std::optional<int32_t> thinking_budget;
        bool in_thinking = false;    // the last sampled marker opened a thinking block
        int32_t thinking = 0;        // tokens sampled inside thinking blocks
    };

    Ctx & at(ContextId ctx);
    ContextPtr new_context(uint32_t n_ctx, uint32_t n_seq);
    // The model's template, applied to the conversation and the options of the request: the prompt in
    // parts (template text and request text), the parser of the reply and the grammar of the sampler.
    std::shared_ptr<const common_chat_session> apply(const std::vector<Message> & messages, const PromptOptions & options,
                                                     bool with_generation_prompt) const;
    Prompt prompt_of(std::vector<Token> tokens, std::shared_ptr<const common_chat_session> session) const;
    // Tokenizes the parts from `first` on: template text may contain special tokens, request text may not.
    std::vector<Token> tokenize_parts(const std::vector<common_chat_prompt_part> & rendered, size_t first) const;
    std::vector<Token> tokenize(std::string_view text, bool add_special, bool parse_special) const;
    std::string probe_key(const PromptOptions & options) const;
    std::vector<size_t> free_per_device() const;
    void learn(const std::vector<size_t> & cost, uint32_t n_ctx);
    void check_state_layout();
    void process(llama_context * ll, llama_batch_ext * batch);

    LlamaEngineConfig cfg_;
    std::vector<float> tensor_split_;
    ModelPtr model_;
    common_chat_templates_ptr templates_;
    const llama_vocab * vocab_ = nullptr;
    std::string tag_;
    std::string base_key_;   // probe_key() of the default options
    int32_t n_vocab_ = 0;
    ThinkingMarkers thinking_;
    int n_devices_ = 0;
    int device_ = -1;            // the device on which a context costs the most: it limits the sessions
    Cost cost_;
    bool moves_supported_ = true;   // false when the state layout is not the one state_layout.h reads
    ContextPtr shared_;             // --batching on: the one context of every session
    BatchPtr shared_batch_;
    std::vector<llama_seq_id> free_slots_;
    std::map<ContextId, Ctx> contexts_;
    std::map<SamplerId, Sampler> samplers_;
    ContextId next_id_ = 1;
    SamplerId next_sampler_ = 1;
    uint64_t next_snapshot_id_ = 1;
    uint64_t calls_ = 1;   // generations, for the debug logits files
};

LlamaEngine::LlamaEngine(const LlamaEngineConfig & config) : cfg_(config) {
    LogCapture::install();
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg_.vocab_only ? 0 : cfg_.n_gpu_layers;
    mp.vocab_only = cfg_.vocab_only;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    // the model copies llama_max_devices() floats: the array has to have that many entries
    tensor_split_.assign(llama_max_devices(), 0.0f);
    for (size_t i = 0; i < cfg_.tensor_split.size() && i < tensor_split_.size(); i++) {
        tensor_split_[i] = cfg_.tensor_split[i];
    }
    mp.tensor_split = cfg_.vocab_only ? nullptr : tensor_split_.data();

    const double t0 = seconds();
    model_.reset(llama_model_load_from_file(cfg_.model_path.c_str(), mp));
    if (!model_) {
        llama_backend_free();
        throw std::runtime_error("the model could not be loaded from \"" + cfg_.model_path + "\" (see the log above)");
    }
    vocab_ = llama_model_get_vocab(model_.get());
    n_vocab_ = llama_vocab_n_tokens(vocab_);
    const auto marker = [this](const char * text) {
        const std::vector<Token> ids = tokenize(text, false, true);
        return ids.size() == 1 ? ids[0] : Token(-1);
    };
    thinking_.open = marker("<|content_thinking|>");
    thinking_.close = marker("<|end_message|>");
    templates_ = common_chat_templates_init(model_.get(), "");
    if (!templates_) {
        model_.reset();
        llama_backend_free();
        throw std::runtime_error("the chat template of the model could not be compiled");
    }
    base_key_ = probe_key(PromptOptions{});
    n_devices_ = ggml_backend_cuda_get_device_count();
    tag_ = "llama-v1:" + basename_of(cfg_.model_path) + ":" + std::to_string(file_bytes(fs::path(cfg_.model_path)));
    log_line("model " + basename_of(cfg_.model_path) + " loaded in " + std::to_string(size_t((seconds() - t0) * 1000)) + " ms: " +
             std::to_string(n_vocab_) + " tokens in the vocabulary, " + std::to_string(n_devices_) + " CUDA device(s), micro-batch " +
             std::to_string(cfg_.n_ubatch));
    if (cfg_.vocab_only) {
        log_line("vocabulary only: no context is created, no state is moved (offline tests of rendering and parsing)");
        return;
    }
    if (cfg_.batching) {
        const std::vector<size_t> before = free_per_device();
        shared_ = new_context(cfg_.slots * cfg_.slot_context_tokens, cfg_.slots);
        if (!shared_) {
            throw std::runtime_error("the shared context of " + std::to_string(cfg_.slots) + " x " + std::to_string(cfg_.slot_context_tokens) +
                                     " tokens could not be created (see the log): fewer --slots or a smaller --slot-context-tokens");
        }
        shared_batch_.reset(llama_batch_ext_init(shared_.get()));
        for (uint32_t i = cfg_.slots; i > 0; i--) {
            free_slots_.push_back(llama_seq_id(i - 1));
        }
        const std::vector<size_t> after = free_per_device();
        std::string per_device;
        for (size_t d = 0; d < after.size(); d++) {
            per_device += (per_device.empty() ? "" : " + ") + std::to_string((before[d] > after[d] ? before[d] - after[d] : 0) >> 20) + " MiB";
        }
        log_line("batching: one context of " + std::to_string(cfg_.slots) + " sequences x " + std::to_string(llama_n_ctx_seq(shared_.get())) +
                 " tokens takes " + per_device + " of VRAM above the model");
    }
    check_state_layout();
}

LlamaEngine::~LlamaEngine() {
    samplers_.clear();
    contexts_.clear();
    shared_batch_.reset();
    shared_.reset();
    templates_.reset();
    model_.reset();
    llama_backend_free();
}

// Proves what every promotion relies on: a state that this build writes for one token parses, is
// accepted by state_holds_tokens() and loads into another context (or sequence). The two contexts also
// calibrate the VRAM estimate. When the proof fails, no state is ever trusted again (every promotion
// then re-prefills, which is always correct).
void LlamaEngine::check_state_layout() {
    ContextId a = 0;
    ContextId b = 0;
    try {
        a = create_context(1024);
        if (!cfg_.batching || cfg_.slots > 1) {
            b = create_context(cfg_.batching ? 1024 : 4096);
        }
        prefill(a, {std::max(0, llama_vocab_bos(vocab_))});
        const std::vector<uint8_t> state = save_state(a);
        std::string why;
        if (!state_matches(state, 1, why)) {
            throw std::runtime_error(why);
        }
        if (b && (!load_state(b, state, why) || !context_holds(b, 1))) {
            throw std::runtime_error("the state does not load into a fresh context: " + why);
        }
        const StateLayout layout = parse_state_layout(state);
        log_line("state layout checked on a one-token state of " + std::to_string(state.size()) + " bytes: full-attention " +
                 std::to_string(layout.full.empty() ? 0 : layout.full[0].cell_count) + " cell(s), sliding-window " +
                 std::to_string(layout.window.empty() ? 0 : layout.window[0].cell_count) + ", recurrent " + std::to_string(layout.recurrent.cell_count));
    } catch (const EngineException &) {
        throw;   // no VRAM for two small contexts: the server cannot work at all, do not start
    } catch (const std::exception & e) {
        moves_supported_ = false;
        log_line("WARNING: the state layout is not the one this server reads (" + std::string(e.what()) +
                 "): no saved state will be used, every promotion re-prefills");
    }
    for (const ContextId id : {a, b}) {
        if (id && contexts_.count(id) != 0) {
            free_context(id);
        }
    }
}

LlamaEngine::Ctx & LlamaEngine::at(ContextId ctx) {
    const auto it = contexts_.find(ctx);
    if (it == contexts_.end()) {
        throw EngineException(EngineError::engine, "llama: unknown context " + std::to_string(ctx));
    }
    return it->second;
}

// ---- VRAM ---------------------------------------------------------------------------------------------------------

std::vector<size_t> LlamaEngine::free_per_device() const {
    std::vector<size_t> free(size_t(std::max(n_devices_, 0)), 0);
    for (int d = 0; d < n_devices_; d++) {
        size_t total = 0;
        ggml_backend_cuda_get_device_memory(d, &free[size_t(d)], &total);
    }
    return free;
}

void LlamaEngine::learn(const std::vector<size_t> & cost, uint32_t n_ctx) {
    if (cost.empty()) {
        return;
    }
    const auto top = std::max_element(cost.begin(), cost.end());
    if (*top == 0) {
        return;
    }
    if (device_ < 0) {
        device_ = int(top - cost.begin());
    }
    const size_t bytes = cost[size_t(device_)];
    if (bytes == 0) {
        return;
    }
    const auto sample = std::make_pair(n_ctx, bytes);
    if (!cost_.low || n_ctx < cost_.low->first) {
        if (cost_.low && cost_.low->first != n_ctx) {
            cost_.high = cost_.low;
        }
        cost_.low = sample;
    } else if (cost_.low->first == n_ctx) {
        cost_.low = sample;
    } else if (!cost_.high || n_ctx >= cost_.high->first) {
        cost_.high = sample;
    }
    if (cost_.high) {
        const int64_t n1 = int64_t(cost_.low->first);
        const int64_t n2 = int64_t(cost_.high->first);
        const int64_t per = n2 > n1 ? (int64_t(cost_.high->second) - int64_t(cost_.low->second)) / (n2 - n1) : 0;
        cost_.per_token = size_t(std::max<int64_t>(0, per));
        cost_.fixed = size_t(std::max<int64_t>(0, int64_t(cost_.low->second) - int64_t(cost_.per_token) * n1));
    } else {
        cost_.per_token = bytes / n_ctx;   // one size so far: charge everything to the tokens
        cost_.fixed = 0;
    }
}

MemoryPicture LlamaEngine::memory_picture() {
    MemoryPicture p;
    if (cfg_.batching) {
        // the budget is the slots: a context costs one of them, whatever its size
        p.known = true;
        p.available = free_slots_.size();
        p.fixed = 1;
        p.per_token = 0;
        p.total = cfg_.slots;
        return p;
    }
    if (n_devices_ <= 0) {
        return p;
    }
    size_t least = SIZE_MAX;
    for (int d = 0; d < n_devices_; d++) {
        size_t free = 0;
        size_t total = 0;
        ggml_backend_cuda_get_device_memory(d, &free, &total);
        if (free < least) {   // the device with the least room
            least = free;
            p.total = total;
        }
    }
    p.available = least;
    if (cost_.low) {
        p.known = true;
        p.fixed = cost_.fixed;
        p.per_token = cost_.per_token;
    }
    return p;
}

ContextPtr LlamaEngine::new_context(uint32_t n_ctx, uint32_t n_seq) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = n_ctx;
    p.n_ubatch = micro_batch_for(n_ctx, cfg_.n_ubatch);
    p.n_batch = std::max(cfg_.n_batch, p.n_ubatch);
    p.n_seq_max = n_seq;
    p.n_threads = cfg_.threads;
    p.n_threads_batch = cfg_.threads;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;   // on with this build
    // The fused layer visits read F16 caches only: with q8_0 every visit runs on the stock nodes.
    const ggml_type kv = cfg_.kv_type == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    p.type_k = kv;
    p.type_v = kv;
    p.offload_kqv = true;
    p.swa_full = false;
    p.kv_unified = cfg_.batching && cfg_.kv_unified;
    p.no_perf = true;
    return ContextPtr(llama_init_from_model(model_.get(), p));
}

ContextId LlamaEngine::create_context(uint32_t n_ctx) {
    if (cfg_.batching) {
        if (n_ctx > cfg_.slot_context_tokens) {
            throw EngineException(EngineError::engine, "llama: the context is larger than a slot (--slot-context-tokens)");
        }
        if (free_slots_.empty()) {
            throw EngineException(EngineError::no_memory, "llama: every slot of the shared context is taken");
        }
        Ctx ctx;
        ctx.ll = shared_.get();
        // the lowest free sequence: the active sequences stay consecutive for as long as possible (see decode())
        const auto lowest = std::min_element(free_slots_.begin(), free_slots_.end());
        ctx.seq = *lowest;
        free_slots_.erase(lowest);
        ctx.n_ctx = cfg_.slot_context_tokens;
        ctx.n_ubatch = llama_n_ubatch(ctx.ll);
        ctx.bytes = 1;
        llama_memory_seq_rm(llama_get_memory(ctx.ll), ctx.seq, -1, -1);
        const ContextId id = next_id_++;
        contexts_.emplace(id, std::move(ctx));
        return id;
    }
    if (n_ctx > cfg_.max_context_tokens) {
        throw EngineException(EngineError::engine, "llama: the context is larger than the engine allows");
    }
    const std::vector<size_t> before = free_per_device();

    Ctx ctx;
    ctx.own = new_context(n_ctx, 1);
    if (!ctx.own) {
        throw EngineException(LogCapture::mentions_memory() ? EngineError::no_memory : EngineError::engine,
                              "llama_init_from_model failed (see the log)");
    }
    ctx.ll = ctx.own.get();
    ctx.batch.reset(llama_batch_ext_init(ctx.ll));
    if (!ctx.batch) {
        throw EngineException(EngineError::engine, "llama_batch_ext_init failed");
    }
    ctx.n_ctx = n_ctx;
    ctx.n_ubatch = llama_n_ubatch(ctx.ll);

    const std::vector<size_t> after = free_per_device();
    std::vector<size_t> cost(after.size());
    for (size_t d = 0; d < after.size(); d++) {
        cost[d] = before[d] > after[d] ? before[d] - after[d] : 0;
    }
    learn(cost, n_ctx);
    for (size_t d = 0; d < after.size(); d++) {
        if (after[d] < cfg_.vram_reserve_bytes) {
            // the context fits, the evaluations in it would not: the library aborts on a failed allocation
            log_line("a context of " + std::to_string(n_ctx) + " tokens would leave " + std::to_string(after[d] >> 20) + " MiB on device " +
                     std::to_string(d) + ", less than the reserve of " + std::to_string(cfg_.vram_reserve_bytes >> 20) + " MiB: refused");
            throw EngineException(EngineError::no_memory, "llama: the context would leave less VRAM than the reserve");
        }
    }
    if (device_ >= 0) {
        ctx.bytes = cost[size_t(device_)];
    }
    std::string per_device;
    for (const size_t bytes : cost) {
        per_device += (per_device.empty() ? "" : " + ") + std::to_string(bytes >> 20) + " MiB";
    }
    log_line("context " + std::to_string(next_id_) + ": n_ctx " + std::to_string(n_ctx) + ", micro-batch " + std::to_string(ctx.n_ubatch) +
             ", takes " + per_device + " of VRAM above the model");
    const ContextId id = next_id_++;
    contexts_.emplace(id, std::move(ctx));
    return id;
}

void LlamaEngine::free_context(ContextId ctx) {
    const auto it = contexts_.find(ctx);
    if (it == contexts_.end()) {
        throw EngineException(EngineError::engine, "llama: free of an unknown context");
    }
    if (cfg_.batching) {
        llama_memory_seq_rm(llama_get_memory(it->second.ll), it->second.seq, -1, -1);
        free_slots_.push_back(it->second.seq);
    }
    contexts_.erase(it);
}

// ---- feeding tokens -----------------------------------------------------------------------------------------------

void LlamaEngine::process(llama_context * ll, llama_batch_ext * batch) {
    if (llama_process(ll, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw EngineException(EngineError::engine, "llama_process failed (see the log)");
    }
}

void LlamaEngine::clear(ContextId ctx) {
    Ctx & c = at(ctx);
    if (cfg_.batching) {
        llama_memory_seq_rm(llama_get_memory(c.ll), c.seq, -1, -1);
    } else {
        // resets every cell and the head of every stream: what is loaded or fed next starts at cell 0,
        // exactly as in a context that was just created
        llama_memory_clear(llama_get_memory(c.ll), true);
    }
    c.has_logits = false;
}

void LlamaEngine::prefill(ContextId ctx, const std::vector<Token> & tokens) {
    Ctx & c = at(ctx);
    if (tokens.size() + closing_headroom() > c.n_ctx) {
        throw EngineException(EngineError::engine, "llama: the prompt does not fit into the context");
    }
    clear(ctx);
    if (cfg_.debug_feed) {
        log_line("eval prefill ctx=" + std::to_string(ctx) + " n_ctx=" + std::to_string(c.n_ctx) + " tokens=" + std::to_string(tokens.size()) +
                 " from position 0: " + feed_list(tokens.data(), tokens.size(), 0));
    }
    const size_t nb = size_t(std::max(cfg_.n_batch, cfg_.n_ubatch));
    for (size_t i = 0; i < tokens.size(); i += nb) {
        const Feed feed{ctx, tokens.data() + i, std::min(nb, tokens.size() - i), i + nb >= tokens.size()};
        decode(std::span<const Feed>(&feed, 1));
    }
}

// One evaluation per context of its own; one evaluation for all the sequences of the shared context.
void LlamaEngine::decode(std::span<const Feed> feeds) {
    const size_t nb = size_t(std::max(cfg_.n_batch, cfg_.n_ubatch));
    llama_batch_ext * batch = nullptr;
    llama_context * ll = nullptr;
    size_t in_batch = 0;
    const auto flush = [&] {
        if (in_batch > 0) {
            process(ll, batch);
            in_batch = 0;
        }
    };
    std::vector<Feed> ordered(feeds.begin(), feeds.end());
    if (cfg_.batching) {
        // With a stream per sequence the library puts sequences into one micro-batch only when their
        // ids are consecutive and ascending in the batch (llama_batch_allocr::split_equal with
        // `sequential`). In any other order every sequence is evaluated on its own, one after the other.
        std::stable_sort(ordered.begin(), ordered.end(), [this](const Feed & a, const Feed & b) { return at(a.ctx).seq < at(b.ctx).seq; });
    }
    for (const Feed & feed : ordered) {
        Ctx & c = at(feed.ctx);
        llama_memory_t mem = llama_get_memory(c.ll);
        llama_pos pos = std::max<llama_pos>(0, llama_memory_seq_pos_max(mem, c.seq) + 1);
        if (size_t(pos) + feed.n > c.n_ctx) {
            throw EngineException(EngineError::engine, "llama: the tokens do not fit into the context");
        }
        if (cfg_.debug_feed && feed.n > 1) {
            log_line("eval ctx=" + std::to_string(feed.ctx) + " n_ctx=" + std::to_string(c.n_ctx) + " pos_max_before=" + std::to_string(pos - 1) +
                     " state_bytes=" + std::to_string(llama_state_seq_get_size(c.ll, c.seq)) + " new_tokens=" + std::to_string(feed.n) + ": " +
                     feed_list(feed.tokens, feed.n, pos));
        }
        llama_batch_ext * target = cfg_.batching ? shared_batch_.get() : c.batch.get();
        if (target != batch) {
            flush();
            batch = target;
            ll = c.ll;
            llama_batch_ext_clear(batch);
        }
        c.has_logits = false;
        for (size_t i = 0; i < feed.n; i++) {
            if (in_batch == nb) {
                flush();
                llama_batch_ext_clear(batch);
            }
            const bool last = i + 1 == feed.n;
            const int32_t idx = llama_batch_ext_add_token(batch, c.seq, feed.tokens[i]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) || !llama_batch_ext_set_output_logits(batch, idx, last && feed.logits)) {
                throw EngineException(EngineError::engine, "llama: cannot build the batch");
            }
            if (last && feed.logits) {
                c.logits = idx;
                c.has_logits = true;
            }
            pos += 1;
            in_batch += 1;
        }
        if (!cfg_.batching) {
            flush();
            batch = nullptr;
            llama_synchronize(c.ll);   // llama_process() returns before the GPU is done: the caller times this
        }
    }
    flush();
    if (cfg_.batching && ll) {
        llama_synchronize(ll);
    }
}

// ---- state --------------------------------------------------------------------------------------------------------

size_t LlamaEngine::held(ContextId ctx) {
    const Ctx & c = at(ctx);
    return size_t(std::max<llama_pos>(0, llama_memory_seq_pos_max(llama_get_memory(c.ll), c.seq) + 1));
}

std::vector<uint8_t> LlamaEngine::save_state(ContextId ctx) {
    const Ctx & c = at(ctx);
    const size_t size = llama_state_seq_get_size(c.ll, c.seq);
    if (size == 0) {
        throw EngineException(EngineError::engine, "llama: the state of the sequence is empty");
    }
    std::vector<uint8_t> state(size);
    const size_t written = llama_state_seq_get_data(c.ll, state.data(), size, c.seq);
    if (written != size) {
        throw EngineException(EngineError::engine, "llama: " + std::to_string(written) + " of " + std::to_string(size) + " state bytes were written");
    }
    return state;
}

bool LlamaEngine::state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) {
    if (!moves_supported_) {
        why = "states of this build are not trusted (the layout check at startup failed)";
        return false;
    }
    return state_holds_tokens(parse_state_layout(state), n_tokens, why);
}

bool LlamaEngine::load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) {
    Ctx & c = at(ctx);
    c.has_logits = false;
    const size_t read = llama_state_seq_set_data(c.ll, state.data(), state.size(), c.seq);
    if (read != state.size()) {
        why = "llama.cpp read " + std::to_string(read) + " of " + std::to_string(state.size()) + " bytes";
        return false;
    }
    if (cfg_.verify_state) {
        // test hook: what the context holds now must be what was set into it
        std::string verdict;
        try {
            const std::vector<uint8_t> back = save_state(ctx);
            if (back.size() == state.size() && std::memcmp(back.data(), state.data(), state.size()) == 0) {
                verdict = "byte-identical";
            } else {
                verdict = "NOT byte-identical";
                const StateLayout a = parse_state_layout(state);
                const StateLayout b = parse_state_layout(back);
                if (a.ok && b.ok) {
                    size_t differing = 0;
                    const StateComparison cmp = compare_state_data(a, state, b, back, differing);
                    verdict += cmp == StateComparison::identical ? "; by position: the same cells in the same order, the same data"
                                 : cmp == StateComparison::same_data_other_order ? "; by position: the same data, another cell order"
                                                                                  : "; by position: DIFFERENT in " + std::to_string(differing) + " cells";
                } else {
                    verdict += "; the read-back does not parse: " + b.error;
                }
            }
        } catch (const std::exception & e) {
            verdict = std::string("the read-back failed: ") + e.what();
        }
        log_line("restore ctx=" + std::to_string(ctx) + ": set " + std::to_string(state.size()) + " bytes, read back: " + verdict +
                 "; the sequence now holds " + std::to_string(held(ctx)) + " tokens");
    }
    return true;
}

bool LlamaEngine::reload_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) {
    clear(ctx);
    return load_state(ctx, state, why);
}

std::shared_ptr<const Snapshot> LlamaEngine::snapshot(ContextId ctx, bool host) {
    Ctx & c = at(ctx);
    auto snap = std::make_shared<Snapshot>();
    snap->held = held(ctx);
    const bool host_copy = host || !cfg_.snapshot_device;
    if (host_copy) {
        const size_t size = llama_state_seq_get_size_ext(c.ll, c.seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (size == 0) {
            throw EngineException(EngineError::engine, "llama: the snapshot of the sequence is empty");
        }
        snap->data.resize(size);
        const size_t written = llama_state_seq_get_data_ext(c.ll, snap->data.data(), size, c.seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (written != size) {
            throw EngineException(EngineError::engine, "llama: " + std::to_string(written) + " of " + std::to_string(size) + " snapshot bytes were written");
        }
    }
    if (cfg_.snapshot_device) {
        // taking a device copy invalidates the one before it, so it is taken after the host copy
        constexpr llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
        const size_t handle_size = llama_state_seq_get_size_ext(c.ll, c.seq, flags);
        std::vector<uint8_t> handle(handle_size);
        if (handle_size > 0 && llama_state_seq_get_data_ext(c.ll, handle.data(), handle_size, c.seq, flags) == handle_size) {
            c.device_id = next_snapshot_id_++;
            c.device_handle = std::move(handle);
            snap->device_id = c.device_id;
        } else {
            c.device_id = 0;
            c.device_handle.clear();
            if (!host_copy) {
                throw EngineException(EngineError::engine, "llama: the device copy of the snapshot failed");
            }
        }
    }
    llama_synchronize(c.ll);
    return snap;
}

bool LlamaEngine::rollback(ContextId ctx, const Snapshot & snap, std::string & why) {
    Ctx & c = at(ctx);
    c.has_logits = false;
    if (held(ctx) < snap.held) {
        why = "the context holds " + std::to_string(held(ctx)) + " tokens, the snapshot is of " + std::to_string(snap.held);
        return false;
    }
    const bool on_device = snap.device_id != 0 && snap.device_id == c.device_id;
    if (!on_device && snap.data.empty()) {
        why = "the snapshot has no host copy and its device copy was replaced by a newer snapshot";
        return false;
    }
    const std::vector<uint8_t> & source = on_device ? c.device_handle : snap.data;
    const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | (on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : 0);
    const size_t read = llama_state_seq_set_data_ext(c.ll, source.data(), source.size(), c.seq, flags);
    llama_synchronize(c.ll);
    if (read != source.size()) {
        why = "llama.cpp read " + std::to_string(read) + " of " + std::to_string(source.size()) + " snapshot bytes";
        return false;
    }
    // always: after the load the recurrent cell sits at snap.held - 1, so the position of the sequence says
    // snap.held while full-attention cells from snap.held on may still be there
    if (!llama_memory_seq_rm(llama_get_memory(c.ll), c.seq, llama_pos(snap.held), -1)) {
        why = "the library refused to drop the cells from position " + std::to_string(snap.held);
        return false;
    }
    if (held(ctx) != snap.held) {
        why = "after the rollback the sequence holds " + std::to_string(held(ctx)) + " tokens, not " + std::to_string(snap.held);
        return false;
    }
    return true;
}

// ---- rendering ----------------------------------------------------------------------------------------------------

std::shared_ptr<const common_chat_session> LlamaEngine::apply(const std::vector<Message> & messages, const PromptOptions & options,
                                                              bool with_generation_prompt) const {
    common_chat_templates_inputs inputs;
    for (const Message & m : messages) {
        common_chat_msg msg;
        msg.role = name(m.role);
        msg.content = m.text;
        msg.reasoning_content = m.reasoning.value_or("");
        if (m.name) {
            msg.tool_name = *m.name;
        }
        if (m.tool_call_id) {
            msg.tool_call_id = *m.tool_call_id;
        }
        if (m.tool_calls) {
            for (const ToolCall & call : *m.tool_calls) {
                msg.tool_calls.push_back(common_chat_tool_call{call.function.name, call.function.arguments, call.id});
            }
        }
        inputs.messages.push_back(std::move(msg));
    }
    for (const Json & fn : options.tools) {
        common_chat_tool t;
        t.name = fn.at("name").get<std::string>();
        t.description = fn.contains("description") && fn.at("description").is_string() ? fn.at("description").get<std::string>() : std::string();
        t.parameters = fn.contains("parameters") && fn.at("parameters").is_object() ? fn.at("parameters").dump() : std::string("{}");
        inputs.tools.push_back(std::move(t));
    }
    inputs.tool_choice = options.tool_choice == "none" ? COMMON_CHAT_TOOL_CHOICE_NONE
                         : options.tool_choice == "required" ? COMMON_CHAT_TOOL_CHOICE_REQUIRED : COMMON_CHAT_TOOL_CHOICE_AUTO;
    inputs.parallel_tool_calls = options.parallel_tool_calls;
    if (!options.effort.empty()) {
        inputs.chat_template_kwargs["reasoning_effort"] = Json(options.effort).dump();   // template variables are JSON texts
    }
    inputs.add_generation_prompt = with_generation_prompt;
    inputs.use_jinja = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;   // the parser extracts the thinking blocks of the output
    try {
        return std::make_shared<const common_chat_session>(templates_.get(), vocab_, inputs);
    } catch (const std::exception & e) {
        throw EngineException(EngineError::engine, "the chat template could not be applied: " + std::string(e.what()));
    }
}

Prompt LlamaEngine::prompt_of(std::vector<Token> tokens, std::shared_ptr<const common_chat_session> session) const {
    Prompt prompt;
    prompt.tokens = std::move(tokens);
    prompt.parser = std::make_shared<LlamaReplyParser>(session, vocab_, thinking_);
    prompt.constraint = std::make_shared<LlamaConstraint>(LlamaConstraint{std::move(session)});
    return prompt;
}

// The template engine returns the prompt in parts: text that came from the template may contain the
// model's special tokens, text that came from a request may not, whatever a user writes. Each part is
// tokenized on its own.
std::vector<Token> LlamaEngine::tokenize_parts(const std::vector<common_chat_prompt_part> & rendered, size_t first) const {
    std::vector<Token> out;
    bool at_start = first == 0;
    for (size_t i = first; i < rendered.size(); i++) {
        const common_chat_prompt_part & part = rendered[i];
        if (part.text.empty()) {
            continue;
        }
        const std::vector<Token> part_tokens = tokenize(part.text, at_start, !part.is_input);
        at_start = false;
        out.insert(out.end(), part_tokens.begin(), part_tokens.end());
    }
    return out;
}

Prompt LlamaEngine::render_prompt(const std::vector<Message> & messages, const PromptOptions & options, bool generate) {
    std::shared_ptr<const common_chat_session> session = apply(messages, options, generate);
    std::vector<Token> tokens = tokenize_parts(session->prompt().parts, 0);
    return prompt_of(std::move(tokens), std::move(session));
}

// The key of the options is the hash of what the template renders for a conversation of one user
// message with them, without the generation prompt: the template decides what counts. For Inkling that
// is the `tool_declare` block (per tool: description, name, parameters and type, keys sorted, the tools
// in the order of the request), so the order of the tools and every byte of their descriptions and
// schemas count, and the order of the members inside a tool does not.
std::string LlamaEngine::probe_key(const PromptOptions & options) const {
    Message probe;
    probe.role = Role::user;
    probe.text = "x";
    Sha256 hash;
    const std::shared_ptr<const common_chat_session> session = apply({probe}, options, false);
    for (const common_chat_prompt_part & part : session->prompt().parts) {
        hash.update(part.is_input ? std::string_view("\x01") : std::string_view("\x02"));
        hash.update(std::to_string(part.text.size()) + ":");
        hash.update(part.text);
    }
    return to_hex(hash.digest());
}

std::string LlamaEngine::prompt_key(const PromptOptions & options) {
    const std::string key = probe_key(options);
    return key == base_key_ ? std::string() : key;
}

namespace {

// The longest prefix of `closing` that `stream` ends with.
size_t closing_already_emitted(const std::vector<Token> & stream, const std::vector<Token> & closing) {
    for (size_t len = std::min(stream.size(), closing.size()); len > 0; len--) {
        if (std::equal(closing.begin(), closing.begin() + std::ptrdiff_t(len), stream.end() - std::ptrdiff_t(len))) {
            return len;
        }
    }
    return 0;
}

size_t count_request_parts(const std::vector<common_chat_prompt_part> & parts) {
    return size_t(std::count_if(parts.begin(), parts.end(), [](const common_chat_prompt_part & part) { return part.is_input; }));
}

}   // namespace

// What the template renders after the reply at `last_reply`, appended to the stored stream.
//
// The reply ends in the rendering of the whole conversation where it ends in the rendering of the
// conversation up to it: after the same number of request parts, and after the template text that
// closes its turn there (`<|end_message|><|content_model_end_sampling|>` for this model). The model may
// have emitted the beginning of that closing text itself; only the rest is added.
std::optional<Prompt> LlamaEngine::continue_prompt(const std::vector<Message> & messages, size_t last_reply, const std::vector<Token> & prefix,
                                                   const PromptOptions & options, bool generate) {
    if (last_reply >= messages.size()) {
        return std::nullopt;
    }
    std::shared_ptr<const common_chat_session> session = apply(messages, options, generate);
    const std::vector<common_chat_prompt_part> & parts = session->prompt().parts;
    const std::vector<Message> through(messages.begin(), messages.begin() + std::ptrdiff_t(last_reply) + 1);
    const std::vector<common_chat_prompt_part> head = apply(through, options, false)->prompt().parts;

    // the reply's last request part, in both renderings
    const size_t in_head = count_request_parts(head);
    if (in_head == 0) {
        return std::nullopt;
    }
    size_t after = parts.size();   // the part after the reply's last request part
    size_t seen = 0;
    for (size_t i = 0; i < parts.size(); i++) {
        if (parts[i].is_input && ++seen == in_head) {
            after = i + 1;
            break;
        }
    }
    size_t head_after = head.size();
    seen = 0;
    for (size_t i = 0; i < head.size(); i++) {
        if (head[i].is_input && ++seen == in_head) {
            head_after = i + 1;
            break;
        }
    }
    if (after == parts.size() && seen != in_head) {
        return std::nullopt;
    }
    // both renderings agree up to there, or the template does not render a prefix as a prefix
    if (after != head_after) {
        return std::nullopt;
    }
    for (size_t i = 0; i < after; i++) {
        if (parts[i].is_input != head[i].is_input || parts[i].text != head[i].text) {
            return std::nullopt;
        }
    }
    std::string closing;   // what closes the reply's turn
    for (size_t i = head_after; i < head.size(); i++) {
        closing += head[i].text;
    }
    std::string template_text;   // the same, and what the template writes before the next request part
    size_t resume = parts.size();
    for (size_t i = after; i < parts.size(); i++) {
        if (parts[i].is_input) {
            resume = i;
            break;
        }
        template_text += parts[i].text;
    }
    if (template_text.compare(0, closing.size(), closing) != 0) {
        return std::nullopt;
    }
    const std::string rest = template_text.substr(closing.size());

    std::vector<Token> out = prefix;
    const std::vector<Token> closing_tokens = tokenize(closing, false, true);
    const size_t emitted = closing_already_emitted(out, closing_tokens);
    out.insert(out.end(), closing_tokens.begin() + std::ptrdiff_t(emitted), closing_tokens.end());
    if (!rest.empty()) {
        const std::vector<Token> rest_tokens = tokenize(rest, false, true);
        out.insert(out.end(), rest_tokens.begin(), rest_tokens.end());
    }
    const std::vector<Token> later = tokenize_parts(parts, resume);
    out.insert(out.end(), later.begin(), later.end());
    return prompt_of(std::move(out), std::move(session));
}

std::vector<Token> LlamaEngine::tokenize(std::string_view text, bool add_special, bool parse_special) const {
    std::vector<Token> out(text.size() + 8);
    int32_t n = llama_tokenize(vocab_, text.data(), int32_t(text.size()), out.data(), int32_t(out.size()), add_special, parse_special);
    if (n < 0) {   // -n: the buffer was n tokens too small
        out.resize(out.size() + size_t(-n));
        n = llama_tokenize(vocab_, text.data(), int32_t(text.size()), out.data(), int32_t(out.size()), add_special, parse_special);
        if (n < 0) {
            throw EngineException(EngineError::engine, "llama: tokenization failed");
        }
    }
    out.resize(size_t(n));
    return out;
}

// ---- sampling -----------------------------------------------------------------------------------------------------

SamplerId LlamaEngine::create_sampler(const Prompt & prompt, const GenParams & params) {
    common_params_sampling sp;
    sp.seed = params.seed.value_or(0);
    sp.temp = float(params.temperature);       // 0: greedy
    sp.top_k = params.top_k.value_or(0);       // 0: the whole vocabulary
    sp.top_p = float(params.top_p.value_or(1.0));
    sp.min_p = float(params.min_p.value_or(0.0));
    sp.penalty_freq = float(params.frequency_penalty);
    sp.penalty_present = float(params.presence_penalty);
    sp.no_perf = true;
    if (prompt.constraint) {
        const auto constraint = std::static_pointer_cast<const LlamaConstraint>(prompt.constraint);
        if (constraint->session) {
            constraint->session->apply_sampling(sp);
        }
    }
    Sampler s;
    s.thinking_budget = params.thinking_budget;
    try {
        s.chain.reset(common_sampler_init(model_.get(), sp));
    } catch (const std::exception & e) {
        throw ApiError(400, "invalid_grammar", std::string("the sampler could not be built for this request: ") + e.what());
    }
    if (!s.chain) {
        throw ApiError(400, "invalid_grammar", "the sampler could not be built for this request (the grammar or the schema does not compile)");
    }
    const SamplerId id = next_sampler_++;
    samplers_.emplace(id, std::move(s));
    return id;
}

void LlamaEngine::free_sampler(SamplerId sampler) {
    if (samplers_.erase(sampler) != 1) {
        throw EngineException(EngineError::engine, "llama: free of an unknown sampler");
    }
}

Token LlamaEngine::sample(ContextId ctx, SamplerId sampler) {
    Ctx & c = at(ctx);
    const auto it = samplers_.find(sampler);
    if (it == samplers_.end()) {
        throw EngineException(EngineError::engine, "llama: unknown sampler");
    }
    if (!c.has_logits) {
        throw EngineException(EngineError::engine, "llama: the context has no logits to sample from");
    }
    c.has_logits = false;
    Sampler & s = it->second;
    if (s.first) {
        s.first = false;
        if (!cfg_.debug_logits_dir.empty()) {
            // test hook: the logits that select the first token of the reply, one file per generation
            const float * logits = llama_get_logits_ith(c.ll, c.logits);
            if (logits) {
                const fs::path file = fs::path(cfg_.debug_logits_dir) / ("call-" + std::to_string(calls_++) + ".bin");
                write_file_atomic(file, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(logits), size_t(n_vocab_) * sizeof(float)));
            }
        }
    }
    // The thinking budget. When it is spent: a block that is open is closed (its closing marker is the
    // token, whatever the logits say), and the marker that opens a block cannot be sampled any more.
    const bool spent = s.thinking_budget && thinking_.known() && s.thinking >= *s.thinking_budget;
    llama_token token = 0;
    if (spent && s.in_thinking) {
        token = thinking_.close;
    } else {
        if (spent) {
            if (float * logits = llama_get_logits_ith(c.ll, c.logits)) {
                logits[thinking_.open] = -std::numeric_limits<float>::infinity();
            }
        }
        token = common_sampler_sample(s.chain.get(), c.ll, c.logits);
    }
    common_sampler_accept(s.chain.get(), token, true);
    if (token == thinking_.open) {
        s.in_thinking = true;
    } else if (token == thinking_.close) {
        s.in_thinking = false;
    } else if (s.in_thinking) {
        s.thinking++;
    }
    return token;
}

std::unique_ptr<Engine> make_llama_engine(const LlamaEngineConfig & config) { return std::make_unique<LlamaEngine>(config); }

}   // namespace kv

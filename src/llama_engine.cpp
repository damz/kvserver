// llama_engine.cpp - the real engine on libllama. The model is loaded once and shared; every session
// gets its own context with a single sequence (id 0, n_seq_max = 1): two sequences in one context are
// not bit-identical for this model (results/agent-store-test.md, section 4).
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
#include <mutex>
#include <vector>

#include "common/chat.h"
#include "ggml-cuda.h"
#include "llama.h"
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

class LlamaEngine final : public Engine {
public:
    explicit LlamaEngine(const LlamaEngineConfig & config);
    ~LlamaEngine() override;

    std::string tag() const override { return tag_; }
    uint32_t max_context_tokens() const override { return cfg_.max_context_tokens; }
    uint32_t closing_headroom() const override { return 16; }
    std::vector<Token> render_prompt(const std::vector<Message> & messages) override { return render(messages, true); }
    std::optional<std::vector<Token>> continue_prompt(const std::vector<Message> & messages, size_t last_reply,
                                                      const std::vector<Token> & prefix) override;

    MemoryPicture memory_picture() override;
    size_t context_bytes(ContextId ctx) override { return at(ctx).bytes; }
    ContextId create_context(uint32_t n_ctx) override;
    void free_context(ContextId ctx) override;
    uint32_t context_capacity(ContextId ctx) override { return at(ctx).n_ctx; }

    void prefill(ContextId ctx, const std::vector<Token> & tokens) override;
    std::vector<uint8_t> save_state(ContextId ctx) override;
    bool state_matches(const std::vector<uint8_t> & state, size_t n_tokens, std::string & why) override;
    bool load_state(ContextId ctx, const std::vector<uint8_t> & state, std::string & why) override;
    bool context_holds(ContextId ctx, size_t n_tokens) override;
    Generation continue_generation(ContextId ctx, const std::vector<Token> & new_tokens, const GenParams & params) override;

private:
    struct Ctx {
        ContextPtr ll;      // released after `batch`: members are destroyed in reverse order
        BatchPtr batch;
        uint32_t n_ctx = 0;
        size_t bytes = 0;   // VRAM the context took on the device where it cost the most
    };
    // what a context costs on one device: a fixed part and a part per token of capacity, fitted
    // through two contexts of different sizes
    struct Cost {
        std::optional<std::pair<uint32_t, size_t>> low;    // (n_ctx, bytes), the smaller size seen
        std::optional<std::pair<uint32_t, size_t>> high;   // the larger size seen
        size_t fixed = 0;
        size_t per_token = 0;
    };

    Ctx & at(ContextId ctx);
    void feed(llama_context * ll, llama_batch_ext * batch, const Token * tokens, size_t n, llama_pos pos0);
    // The model's template, applied to the conversation. The result carries the prompt in parts (template
    // text and request text), the parser for the model's output and the delimiters between messages.
    common_chat_params apply(const std::vector<Message> & messages, bool with_generation_prompt) const;
    // Keeps what a generation call needs to split the model's output: the parser of the prompt applied last.
    void keep_parser(common_chat_params & applied);
    // Tokenizes the parts from `first` on: template text may contain special tokens, request text may not.
    std::vector<Token> tokenize_parts(const std::vector<common_chat_prompt_part> & rendered, size_t first) const;
    std::vector<Token> render(const std::vector<Message> & messages, bool with_generation_prompt);
    // The model's own parser splits what it wrote into the reply (first) and its thinking (second).
    std::pair<std::string, std::string> split_reply(const std::string & raw) const;
    std::vector<Token> tokenize(std::string_view text, bool add_special, bool parse_special) const;
    std::string piece(llama_token token, bool special) const;
    std::vector<size_t> free_per_device() const;
    void learn(const std::vector<size_t> & cost, uint32_t n_ctx);
    void check_state_layout();

    LlamaEngineConfig cfg_;
    std::vector<float> tensor_split_;
    ModelPtr model_;
    common_chat_templates_ptr templates_;
    common_peg_arena parser_;                 // the parser of the model's output, from the prompt applied last
    common_chat_format format_ = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    std::string generation_prompt_;
    const llama_vocab * vocab_ = nullptr;
    std::string tag_;
    int32_t n_vocab_ = 0;
    int n_devices_ = 0;
    int device_ = -1;            // the device on which a context costs the most: it limits the sessions
    Cost cost_;
    bool moves_supported_ = true;   // false when the state layout is not the one state_layout.h reads
    std::map<ContextId, Ctx> contexts_;
    ContextId next_id_ = 1;
    uint64_t calls_ = 1;   // generation calls, for the debug logits files
};

LlamaEngine::LlamaEngine(const LlamaEngineConfig & config) : cfg_(config) {
    LogCapture::install();
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg_.n_gpu_layers;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    // the model copies llama_max_devices() floats: the array has to have that many entries
    tensor_split_.assign(llama_max_devices(), 0.0f);
    for (size_t i = 0; i < cfg_.tensor_split.size() && i < tensor_split_.size(); i++) {
        tensor_split_[i] = cfg_.tensor_split[i];
    }
    mp.tensor_split = tensor_split_.data();

    const double t0 = seconds();
    model_.reset(llama_model_load_from_file(cfg_.model_path.c_str(), mp));
    if (!model_) {
        llama_backend_free();
        throw std::runtime_error("the model could not be loaded from \"" + cfg_.model_path + "\" (see the log above)");
    }
    vocab_ = llama_model_get_vocab(model_.get());
    n_vocab_ = llama_vocab_n_tokens(vocab_);
    templates_ = common_chat_templates_init(model_.get(), "");
    if (!templates_) {
        model_.reset();
        llama_backend_free();
        throw std::runtime_error("the chat template of the model could not be compiled");
    }
    n_devices_ = ggml_backend_cuda_get_device_count();
    tag_ = "llama-v1:" + basename_of(cfg_.model_path) + ":" + std::to_string(file_bytes(fs::path(cfg_.model_path)));
    log_line("model " + basename_of(cfg_.model_path) + " loaded in " + std::to_string(size_t((seconds() - t0) * 1000)) + " ms: " +
             std::to_string(n_vocab_) + " tokens in the vocabulary, " + std::to_string(n_devices_) + " CUDA device(s), micro-batch " +
             std::to_string(cfg_.n_ubatch));
    check_state_layout();
}

LlamaEngine::~LlamaEngine() {
    contexts_.clear();
    templates_.reset();
    model_.reset();
    llama_backend_free();
}

// Proves what every promotion relies on: a state that this build writes for one token parses, is
// accepted by state_holds_tokens() and loads into a fresh context. The two contexts also calibrate the
// VRAM estimate. When the proof fails, no state is ever trusted again (every promotion then
// re-prefills, which is always correct).
void LlamaEngine::check_state_layout() {
    ContextId a = 0;
    ContextId b = 0;
    try {
        a = create_context(1024);
        b = create_context(4096);
        prefill(a, {std::max(0, llama_vocab_bos(vocab_))});
        const std::vector<uint8_t> state = save_state(a);
        std::string why;
        if (!state_matches(state, 1, why)) {
            throw std::runtime_error(why);
        }
        if (!load_state(b, state, why) || !context_holds(b, 1)) {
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
    if (n_devices_ <= 0) {
        return p;
    }
    const std::vector<size_t> free = free_per_device();
    p.available = *std::min_element(free.begin(), free.end());   // the device with the least room
    if (cost_.low) {
        p.known = true;
        p.fixed = cost_.fixed;
        p.per_token = cost_.per_token;
    }
    return p;
}

ContextId LlamaEngine::create_context(uint32_t n_ctx) {
    if (n_ctx > cfg_.max_context_tokens) {
        throw EngineException(EngineError::engine, "llama: the context is larger than the engine allows");
    }
    const std::vector<size_t> before = free_per_device();

    llama_context_params p = llama_context_default_params();
    p.n_ctx = n_ctx;
    p.n_batch = std::max(cfg_.n_batch, cfg_.n_ubatch);
    p.n_ubatch = cfg_.n_ubatch;
    p.n_seq_max = 1;
    p.n_threads = cfg_.threads;
    p.n_threads_batch = cfg_.threads;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;   // on with this build
    p.type_k = GGML_TYPE_F16;
    p.type_v = GGML_TYPE_F16;
    p.offload_kqv = true;
    p.swa_full = false;
    p.kv_unified = false;
    p.no_perf = true;

    Ctx ctx;
    ctx.ll.reset(llama_init_from_model(model_.get(), p));
    if (!ctx.ll) {
        throw EngineException(LogCapture::mentions_memory() ? EngineError::no_memory : EngineError::engine,
                              "llama_init_from_model failed (see the log)");
    }
    ctx.batch.reset(llama_batch_ext_init(ctx.ll.get()));
    if (!ctx.batch) {
        throw EngineException(EngineError::engine, "llama_batch_ext_init failed");
    }
    ctx.n_ctx = n_ctx;

    const std::vector<size_t> after = free_per_device();
    std::vector<size_t> cost(after.size());
    for (size_t d = 0; d < after.size(); d++) {
        cost[d] = before[d] > after[d] ? before[d] - after[d] : 0;
    }
    learn(cost, n_ctx);
    if (device_ >= 0) {
        ctx.bytes = cost[size_t(device_)];
    }
    std::string per_device;
    for (const size_t bytes : cost) {
        per_device += (per_device.empty() ? "" : " + ") + std::to_string(bytes >> 20) + " MiB";
    }
    log_line("context " + std::to_string(next_id_) + ": n_ctx " + std::to_string(n_ctx) + " takes " + per_device +
             " of VRAM above the model");
    const ContextId id = next_id_++;
    contexts_.emplace(id, std::move(ctx));
    return id;
}

void LlamaEngine::free_context(ContextId ctx) {
    if (contexts_.erase(ctx) != 1) {
        throw EngineException(EngineError::engine, "llama: free of an unknown context");
    }
}

// ---- feeding tokens -----------------------------------------------------------------------------------------------

// n tokens of sequence 0 at positions pos0..pos0+n-1, in chunks of one batch; logits for the last one
void LlamaEngine::feed(llama_context * ll, llama_batch_ext * batch, const Token * tokens, size_t n, llama_pos pos0) {
    const size_t nb = size_t(std::max(cfg_.n_batch, cfg_.n_ubatch));
    for (size_t i = 0; i < n;) {
        const size_t k = std::min(n - i, nb);
        llama_batch_ext_clear(batch);
        for (size_t j = 0; j < k; j++) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i + j]);
            llama_pos pos = llama_pos(pos0 + llama_pos(i + j));
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch, idx, i + k == n && j + 1 == k)) {
                throw EngineException(EngineError::engine, "llama: cannot build the batch");
            }
        }
        if (llama_process(ll, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            throw EngineException(EngineError::engine, "llama_process failed (see the log)");
        }
        i += k;
    }
}

void LlamaEngine::prefill(ContextId ctx, const std::vector<Token> & tokens) {
    Ctx & c = at(ctx);
    if (tokens.size() + closing_headroom() > c.n_ctx) {
        throw EngineException(EngineError::engine, "llama: the prompt does not fit into the context");
    }
    llama_memory_clear(llama_get_memory(c.ll.get()), true);
    if (cfg_.debug_feed) {
        log_line("eval prefill ctx=" + std::to_string(ctx) + " n_ctx=" + std::to_string(c.n_ctx) + " tokens=" + std::to_string(tokens.size()) +
                 " from position 0: " + feed_list(tokens.data(), tokens.size(), 0));
    }
    if (!tokens.empty()) {
        feed(c.ll.get(), c.batch.get(), tokens.data(), tokens.size(), 0);
    }
    llama_synchronize(c.ll.get());   // llama_process() returns before the GPU is done: the caller times this
}

// ---- state --------------------------------------------------------------------------------------------------------

std::vector<uint8_t> LlamaEngine::save_state(ContextId ctx) {
    llama_context * ll = at(ctx).ll.get();
    const size_t size = llama_state_seq_get_size(ll, 0);
    if (size == 0) {
        throw EngineException(EngineError::engine, "llama: the state of the sequence is empty");
    }
    std::vector<uint8_t> state(size);
    const size_t written = llama_state_seq_get_data(ll, state.data(), size, 0);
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
    llama_context * ll = at(ctx).ll.get();
    const size_t read = llama_state_seq_set_data(ll, state.data(), state.size(), 0);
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
                 "; the sequence now holds " + std::to_string(llama_memory_seq_pos_max(llama_get_memory(ll), 0) + 1) + " tokens");
    }
    return true;
}

bool LlamaEngine::context_holds(ContextId ctx, size_t n_tokens) {
    llama_context * ll = at(ctx).ll.get();
    return size_t(llama_memory_seq_pos_max(llama_get_memory(ll), 0) + 1) == n_tokens;
}

// ---- rendering ----------------------------------------------------------------------------------------------------

// The model's template, applied to the conversation. The result carries the prompt in parts (template
// text and request text), the parser for the model's output and the delimiters between messages.
common_chat_params LlamaEngine::apply(const std::vector<Message> & messages, bool with_generation_prompt) const {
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
    inputs.add_generation_prompt = with_generation_prompt;
    inputs.use_jinja = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;   // the parser extracts the thinking blocks of the output
    try {
        return common_chat_templates_apply(templates_.get(), inputs);
    } catch (const std::exception & e) {
        throw EngineException(EngineError::engine, "the chat template could not be applied: " + std::string(e.what()));
    }
}

// What a generation call needs to split the output: the parser of the prompt that was applied last.
void LlamaEngine::keep_parser(common_chat_params & applied) {
    parser_ = std::move(applied.parser);
    format_ = applied.format;
    generation_prompt_ = applied.generation_prompt;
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

std::vector<Token> LlamaEngine::render(const std::vector<Message> & messages, bool with_generation_prompt) {
    common_chat_params applied = apply(messages, with_generation_prompt);
    keep_parser(applied);
    return tokenize_parts(applied.prompt.parts, 0);
}

namespace {

bool has_text(const std::optional<std::string> & text) { return text.has_value() && !text->empty(); }

// where the next message begins in template text that follows a message: the first of the delimiters
size_t next_message(const std::string & text, const common_chat_msg_delimiters & delimiters) {
    size_t cut = text.size();
    for (const common_chat_msg_delimiter & d : delimiters.delimiters) {
        if (!d.delimiter.empty()) {
            const size_t at = text.find(d.delimiter);
            cut = std::min(cut, at);
        }
    }
    return cut;
}

// The longest prefix of `closing` that `stream` ends with.
size_t closing_already_emitted(const std::vector<Token> & stream, const std::vector<Token> & closing) {
    for (size_t len = std::min(stream.size(), closing.size()); len > 0; len--) {
        if (std::equal(closing.begin(), closing.begin() + std::ptrdiff_t(len), stream.end() - std::ptrdiff_t(len))) {
            return len;
        }
    }
    return 0;
}

}   // namespace

std::optional<std::vector<Token>> LlamaEngine::continue_prompt(const std::vector<Message> & messages, size_t last_reply,
                                                               const std::vector<Token> & prefix) {
    if (last_reply >= messages.size()) {
        return std::nullopt;
    }
    const Message & reply = messages[last_reply];
    if (reply.text.empty() && !has_text(reply.reasoning)) {
        return std::nullopt;
    }
    common_chat_params applied = apply(messages, true);
    keep_parser(applied);
    const std::vector<common_chat_prompt_part> & parts = applied.prompt.parts;

    // The reply's blocks come after everything the conversation before it renders. A block of the
    // reply is a request part equal to its thinking or to its text.
    const std::vector<Message> before(messages.begin(), messages.begin() + std::ptrdiff_t(last_reply));
    const size_t parts_before = std::count_if(apply(before, false).prompt.parts.begin(), apply(before, false).prompt.parts.end(),
                                              [](const common_chat_prompt_part & part) { return part.is_input; });
    size_t request_parts_seen = 0;
    size_t after = std::numeric_limits<size_t>::max();   // the part after the reply's last block
    bool thinking_found = false;
    bool text_found = false;
    for (size_t i = 0; i < parts.size(); i++) {
        if (!parts[i].is_input) {
            continue;
        }
        if (request_parts_seen < parts_before) {
            request_parts_seen++;
        } else if (!thinking_found && has_text(reply.reasoning) && parts[i].text == *reply.reasoning) {
            thinking_found = true;
            after = i + 1;
        } else if (!text_found && !reply.text.empty() && parts[i].text == reply.text) {
            text_found = true;
            after = i + 1;
        } else {
            break;
        }
    }
    if (after == std::numeric_limits<size_t>::max()) {
        return std::nullopt;   // the template does not render the reply's text as it is stored
    }

    // The template text right after the reply's last block, up to the next message, closes the turn:
    // its end-of-turn markers and, for the last message, the generation prompt.
    std::string template_text;
    size_t resume = parts.size();
    for (size_t i = after; i < parts.size(); i++) {
        if (parts[i].is_input) {
            resume = i;
            break;
        }
        template_text += parts[i].text;
    }
    const size_t cut = next_message(template_text, applied.message_delimiters);
    const std::string closing = template_text.substr(0, cut);
    const std::string rest = template_text.substr(cut);

    std::vector<Token> out = prefix;
    // The model may have emitted the beginning of that itself before it was cut off at max_tokens:
    // only what it did not emit is added.
    const std::vector<Token> closing_tokens = tokenize(closing, false, true);
    const size_t emitted = closing_already_emitted(out, closing_tokens);
    out.insert(out.end(), closing_tokens.begin() + std::ptrdiff_t(emitted), closing_tokens.end());
    if (!rest.empty()) {
        const std::vector<Token> rest_tokens = tokenize(rest, false, true);
        out.insert(out.end(), rest_tokens.begin(), rest_tokens.end());
    }
    const std::vector<Token> later = tokenize_parts(parts, resume);
    out.insert(out.end(), later.begin(), later.end());
    return out;
}

// What the model wrote, with its markers, is split by the model's own parser (the one llama-server
// uses) into the reply and its thinking. A reply that was cut off at max_tokens is not a complete
// output: it is parsed as the partial output it is. Without a parser everything is the reply.
std::pair<std::string, std::string> LlamaEngine::split_reply(const std::string & raw) const {
    if (parser_.empty()) {
        return {raw, std::string()};
    }
    common_chat_parser_params params;
    params.format = format_;
    params.generation_prompt = common_chat_input(generation_prompt_);
    for (const bool partial : {false, true}) {
        try {
            const common_chat_msg msg = common_chat_peg_parse(parser_, common_chat_input(raw), partial, params);
            if (msg.empty()) {
                continue;
            }
            const std::string content = msg.content_parts.empty() ? msg.content : msg.render_content();
            return {content, msg.reasoning_content};
        } catch (const std::exception &) {
            if (partial) {
                return {raw, std::string()};
            }
        }
    }
    return {raw, std::string()};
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

// `special`: the model's special tokens are written as their text ("<|content_text|>"), not dropped
std::string LlamaEngine::piece(llama_token token, bool special) const {
    char buf[512];
    const int32_t n = llama_token_to_piece(vocab_, token, buf, int32_t(sizeof buf), 0, special);
    return n > 0 ? std::string(buf, size_t(n)) : std::string();
}

// ---- generation ---------------------------------------------------------------------------------------------------

Generation LlamaEngine::continue_generation(ContextId ctx, const std::vector<Token> & new_tokens, const GenParams & params) {
    Ctx & c = at(ctx);
    llama_context * ll = c.ll.get();
    llama_memory_t mem = llama_get_memory(ll);
    llama_pos next = std::max<llama_pos>(0, llama_memory_seq_pos_max(mem, 0) + 1);
    if (size_t(next) + new_tokens.size() + size_t(params.max_tokens) + closing_headroom() > c.n_ctx) {
        throw EngineException(EngineError::engine, "llama: the request does not fit into the context");
    }
    if (cfg_.debug_feed) {
        log_line("eval ctx=" + std::to_string(ctx) + " n_ctx=" + std::to_string(c.n_ctx) + " pos_max_before=" + std::to_string(next - 1) +
                 " state_bytes=" + std::to_string(llama_state_seq_get_size(ll, 0)) + " new_tokens=" + std::to_string(new_tokens.size()) +
                 ": " + feed_list(new_tokens.data(), new_tokens.size(), next));
    }
    const double t_feed = seconds();
    if (!new_tokens.empty()) {
        feed(ll, c.batch.get(), new_tokens.data(), new_tokens.size(), next);
        next += llama_pos(new_tokens.size());
        llama_synchronize(ll);   // so that the prefill of these tokens is not counted as generation
    }
    const double t_generate = seconds();
    // with no new tokens the logits of the last token of prefill() are used: that is only valid right
    // after a prefill of this context (the service guarantees it), never after a restore

    SamplerPtr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (params.temperature > 0.0) {
        if (params.top_k.has_value() && *params.top_k > 0) {
            llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(*params.top_k));
        }
        if (params.top_p.has_value() && *params.top_p < 1.0) {
            llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(*params.top_p, 1));
        }
        llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(params.temperature));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(params.seed.value_or(0)));
    } else {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    }
    std::vector<llama_token_data> candidates;
    candidates.resize(size_t(n_vocab_));
    bool first_row_kept = false;

    Generation g;
    for (int32_t i = 0; i < params.max_tokens; i++) {
        const float * logits = llama_get_logits_ith(ll, -1);
        if (!logits) {
            throw EngineException(EngineError::engine, "llama: no logits for the last token");
        }
        for (int32_t t = 0; t < n_vocab_; t++) {
            candidates[size_t(t)] = llama_token_data{t, logits[t], 0.0f};
        }
        if (!first_row_kept && !cfg_.debug_logits_dir.empty()) {
            // test hook: the logits that select the first token of the reply, one file per call
            first_row_kept = true;
            const fs::path file = fs::path(cfg_.debug_logits_dir) / ("call-" + std::to_string(calls_++) + ".bin");
            write_file_atomic(file, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(logits), size_t(n_vocab_) * sizeof(float)));
        }
        llama_token_data_array cur_p{candidates.data(), candidates.size(), -1, false};
        llama_sampler_apply(chain.get(), &cur_p);
        const llama_token token = cur_p.selected >= 0 && size_t(cur_p.selected) < cur_p.size ? cur_p.data[size_t(cur_p.selected)].id
                                                                                               : llama_token(0);
        if (llama_vocab_is_eog(vocab_, token)) {
            break;   // the end of the turn: it is the pending token of the next call
        }
        g.tokens.push_back(token);
        g.text += piece(token, true);
        if (g.tokens.size() >= size_t(params.max_tokens)) {
            break;   // the last sampled token stays pending too
        }
        feed(ll, c.batch.get(), &token, 1, next);
        next += 1;
    }
    g.held = size_t(std::max<llama_pos>(0, llama_memory_seq_pos_max(mem, 0) + 1));
    g.stopped_at_limit = g.tokens.size() >= size_t(params.max_tokens);
    const std::pair<std::string, std::string> split = split_reply(g.text);
    g.content = split.first;
    g.reasoning = split.second;
    g.feed_ms = (t_generate - t_feed) * 1000.0;
    g.generate_ms = (seconds() - t_generate) * 1000.0;
    return g;
}

std::unique_ptr<Engine> make_llama_engine(const LlamaEngineConfig & config) { return std::make_unique<LlamaEngine>(config); }

}   // namespace kv

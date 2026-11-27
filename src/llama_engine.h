// llama_engine.h - the real engine on libllama (Stage 2). One context per session, one sequence per
// context (id 0). The model is loaded once and shared by every context.
#pragma once

#include <memory>

#include "engine.h"

namespace kv {

struct LlamaEngineConfig {
    std::string model_path;
    int n_gpu_layers = 99;                               // every layer on the GPUs
    std::vector<float> tensor_split = {0.235f, 0.765f};  // the split that works for this model
    std::string kv_type = "f16";                         // type of the K and V caches: f16 or q8_0
    int threads = 16;
    uint32_t n_batch = 2048;
    // The micro-batch sets the size of the compute buffers, and those dominate the VRAM of a context:
    // an 8192-token context of this model costs about 1.7 GiB on the second GPU with the default 512
    // and about 0.4 GiB with 64 (results/agent-store-test.md, section 6). Small = more sessions.
    uint32_t n_ubatch = 64;
    uint32_t max_context_tokens = 65536;
    // VRAM that has to stay free on every device after a context is created: an evaluation allocates
    // more (work buffers of the kernels), and the library aborts the process when that fails.
    size_t vram_reserve_bytes = size_t(512) << 20;
    // true: one context holds every live session as a sequence of its own (`slots` of them, each with
    // `slot_context_tokens` of capacity), and one evaluation serves all of them. false: one context per session.
    bool batching = false;
    uint32_t slots = 4;
    uint32_t slot_context_tokens = 16384;
    // With batching: one pool of KV cells for all sequences (the library's kv_unified) instead of one stream per sequence.
    bool kv_unified = false;
    // Loads the vocabulary and the chat template only: no weights, no GPU, no context. For the offline
    // tests of rendering and parsing (kv-offline-tests).
    bool vocab_only = false;
    // A snapshot also keeps a copy of its tensors on the device (2 ms instead of 100 ms to take, 2 ms
    // instead of 37 ms to load). The library keeps one per sequence: only the newest snapshot of a
    // context loads from the device, the others from host RAM.
    bool snapshot_device = true;
    std::string debug_logits_dir;   // test hook: the first logits row of every generation call goes there
    bool debug_feed = false;        // test hook: one log line per evaluation (tokens, positions, state size)
    bool verify_state = false;      // test hook: every loaded state is read back and compared with what was set
};

// Loads the model (blocks for tens of seconds) and returns the engine. Throws std::runtime_error
// when the model cannot be loaded.
std::unique_ptr<Engine> make_llama_engine(const LlamaEngineConfig & config);

}   // namespace kv

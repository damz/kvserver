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
    int threads = 16;
    uint32_t n_batch = 2048;
    // The micro-batch sets the size of the compute buffers, and those dominate the VRAM of a context:
    // an 8192-token context of this model costs about 1.7 GiB on the second GPU with the default 512
    // and about 0.4 GiB with 64 (results/agent-store-test.md, section 6). Small = more sessions.
    uint32_t n_ubatch = 64;
    uint32_t max_context_tokens = 65536;
    // Loads the vocabulary and the chat template only: no weights, no GPU, no context. For the offline
    // tests of rendering and parsing (kv-offline-tests).
    bool vocab_only = false;
    std::string debug_logits_dir;   // test hook: the first logits row of every generation call goes there
    bool debug_feed = false;        // test hook: one log line per evaluation (tokens, positions, state size)
    bool verify_state = false;      // test hook: every loaded state is read back and compared with what was set
};

// Loads the model (blocks for tens of seconds) and returns the engine. Throws std::runtime_error
// when the model cannot be loaded.
std::unique_ptr<Engine> make_llama_engine(const LlamaEngineConfig & config);

class ReplySplitter;
// For the offline tests: the parser of the model's output, from the prompt the engine applied last.
const ReplySplitter & llama_reply_splitter(const Engine & engine);

}   // namespace kv

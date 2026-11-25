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
    uint32_t n_ubatch = 512;
    uint32_t max_context_tokens = 65536;
};

// Loads the model (blocks for tens of seconds) and returns the engine. Throws std::runtime_error
// when the model cannot be loaded.
std::unique_ptr<Engine> make_llama_engine(const LlamaEngineConfig & config);

}   // namespace kv

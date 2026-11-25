// llama_engine_stub.cpp - used when the server is built without llama.cpp (KV_WITH_LLAMA=OFF).
#include "llama_engine.h"

#include <stdexcept>

namespace kv {

std::unique_ptr<Engine> make_llama_engine(const LlamaEngineConfig &) {
    throw std::runtime_error("this build of kv-server has no llama.cpp engine (built with KV_WITH_LLAMA=OFF)");
}

}   // namespace kv

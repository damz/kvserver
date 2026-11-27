# kv-server: sessions with an explicit KV cache tier (disk / RAM / vRAM) and hash-checked continuations.
#
#   cmake -S tools/kv-server -B tools/kv-server/build && cmake --build tools/kv-server/build -j
#   cmake -S tools/kv-server -B tools/kv-server/build-asan -DKV_SANITIZE=ON -DKV_WITH_LLAMA=OFF
#   cmake --build tools/kv-server/build-asan -j && (cd tools/kv-server && ./tests/run.sh build-asan)
#
# KV_WITH_LLAMA=ON links the llama.cpp tree in KV_LLAMA_TREE (nothing in that tree is modified).
# Every file of this project is compiled with -Wall -Wextra -Wpedantic -Werror. The two vendored
# libraries of the tree (nlohmann/json, cpp-httplib) are used as headers / compiled as they are.
cmake_minimum_required(VERSION 3.16)
project(kv-server CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KV_WITH_LLAMA "Build the real engine against llama.cpp" ON)
option(KV_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(KV_LLAMA_TREE "/home/damz/Optimize/llama.cpp-serve" CACHE PATH "llama.cpp tree: branch visit-fused (prefill-depth + fused visit), build-cuda")

# The tree is a cache variable: a build directory configured earlier keeps the tree it was configured with.
message(STATUS "kv-server: llama.cpp tree ${KV_LLAMA_TREE}")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(KV_WARNINGS -Wall -Wextra -Wpedantic -Werror)
if(KV_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)

# cpp-httplib, compiled from the vendored source without our warning set (third-party code).
add_library(kvhttplib STATIC ${KV_LLAMA_TREE}/vendor/cpp-httplib/httplib.cpp)
target_include_directories(kvhttplib SYSTEM PUBLIC ${KV_LLAMA_TREE}/vendor/cpp-httplib)
target_compile_definitions(kvhttplib PRIVATE CPPHTTPLIB_THREAD_POOL_COUNT=8)
target_link_libraries(kvhttplib PUBLIC Threads::Threads)

# Everything except the model backend.
add_library(kvcore STATIC
  src/util.cpp src/etag.cpp src/types.cpp src/validate.cpp src/store.cpp src/headers.cpp
  src/state_layout.cpp src/fake_engine.cpp src/service.cpp src/service_turn.cpp src/service_edit.cpp src/http.cpp src/snapshot_policy.cpp src/prompt_order.cpp src/prefix_cache.cpp src/service_prefix.cpp)
target_include_directories(kvcore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(kvcore SYSTEM PUBLIC ${KV_LLAMA_TREE}/vendor)   # nlohmann/json
target_include_directories(kvcore SYSTEM PRIVATE ${KV_LLAMA_TREE}/vendor/cpp-httplib)
target_compile_options(kvcore PRIVATE ${KV_WARNINGS})
target_compile_definitions(kvcore PRIVATE CPPHTTPLIB_THREAD_POOL_COUNT=8)
target_link_libraries(kvcore PUBLIC kvhttplib OpenSSL::Crypto)

if(KV_WITH_LLAMA AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/llama_engine.cpp)
  set(KV_LLAMA_BIN ${KV_LLAMA_TREE}/build-cuda/bin)
  add_library(kvllama STATIC src/llama_engine.cpp src/reply_split.cpp)
  # common/ for the Jinja engine of the chat template (libllama-common): llama_chat_apply_template()
  # of libllama cannot apply the template of this model
  target_include_directories(kvllama SYSTEM PRIVATE ${KV_LLAMA_TREE}/include ${KV_LLAMA_TREE}/ggml/include
                                                 ${KV_LLAMA_TREE}/common ${KV_LLAMA_TREE})
  target_compile_options(kvllama PRIVATE ${KV_WARNINGS})
  target_link_libraries(kvllama PUBLIC kvcore)
  set(KV_RPATH "${KV_LLAMA_BIN}" CACHE STRING "run path of the binaries that link the llama.cpp libraries")
  target_link_options(kvllama PUBLIC "-L${KV_LLAMA_BIN}" "-Wl,-rpath,${KV_RPATH}")
  target_link_libraries(kvllama PUBLIC llama ggml ggml-base ggml-cpu ggml-cuda llama-common)
else()
  if(KV_WITH_LLAMA)
    message(STATUS "src/llama_engine.cpp is not there: building without the llama.cpp engine")
  endif()
  add_library(kvllama STATIC src/llama_engine_stub.cpp)
  target_compile_options(kvllama PRIVATE ${KV_WARNINGS})
  target_link_libraries(kvllama PUBLIC kvcore)
endif()

if(KV_SANITIZE)
  set(KV_BIN ${CMAKE_CURRENT_SOURCE_DIR}/bin-asan)
else()
  set(KV_BIN ${CMAKE_CURRENT_SOURCE_DIR}/bin)
endif()

add_executable(kv-server src/main.cpp)
target_compile_options(kv-server PRIVATE ${KV_WARNINGS})
target_link_libraries(kv-server PRIVATE kvllama)
set_target_properties(kv-server PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${KV_BIN})

# Offline tests of the model backend: the vocabulary of the model only, no weights, no GPU (a few seconds).
if(KV_WITH_LLAMA)
  add_executable(kv-offline-tests tests/offline/engine_offline_test.cpp tests/unit/test_main.cpp)
  target_include_directories(kv-offline-tests PRIVATE src tests/unit)
  target_include_directories(kv-offline-tests SYSTEM PRIVATE ${KV_LLAMA_TREE}/include ${KV_LLAMA_TREE}/ggml/include
                                                                 ${KV_LLAMA_TREE}/common ${KV_LLAMA_TREE})
  target_compile_options(kv-offline-tests PRIVATE ${KV_WARNINGS})
  target_link_libraries(kv-offline-tests PRIVATE kvllama)
  set_target_properties(kv-offline-tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${KV_BIN})
endif()

# Library-level throughput of the ways to decode several sessions at once (GPU; run under bench/gpu-run.sh).
if(KV_WITH_LLAMA)
  add_executable(kv-sched-bench bench/sched_bench.cpp)
  target_include_directories(kv-sched-bench SYSTEM PRIVATE ${KV_LLAMA_TREE}/include ${KV_LLAMA_TREE}/ggml/include)
  target_compile_options(kv-sched-bench PRIVATE ${KV_WARNINGS})
  target_link_options(kv-sched-bench PRIVATE "-L${KV_LLAMA_BIN}" "-Wl,-rpath,${KV_LLAMA_BIN}")
  target_link_libraries(kv-sched-bench PRIVATE llama ggml ggml-base ggml-cpu ggml-cuda)
  set_target_properties(kv-sched-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${KV_BIN})
endif()

# The composition of a prompt on the vocabulary alone (no GPU).
if(KV_WITH_LLAMA)
  add_executable(kv-render-probe bench/render_probe.cpp)
  target_include_directories(kv-render-probe SYSTEM PRIVATE ${KV_LLAMA_TREE}/include ${KV_LLAMA_TREE}/ggml/include
                                                               ${KV_LLAMA_TREE}/common ${KV_LLAMA_TREE})
  target_compile_options(kv-render-probe PRIVATE ${KV_WARNINGS})
  target_link_libraries(kv-render-probe PRIVATE kvllama)
  set_target_properties(kv-render-probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${KV_BIN})
endif()

# Unit tests: no model, no GPU.
add_executable(kv-unit-tests
  tests/unit/test_main.cpp tests/unit/test_framework.h
  tests/unit/sha256_test.cpp tests/unit/etag_test.cpp tests/unit/validate_test.cpp
  tests/unit/headers_test.cpp tests/unit/store_test.cpp tests/unit/service_test.cpp
  tests/unit/state_layout_test.cpp tests/unit/snapshot_policy_test.cpp tests/unit/prompt_order_test.cpp tests/unit/prefix_cache_test.cpp)
target_include_directories(kv-unit-tests PRIVATE src)
target_compile_options(kv-unit-tests PRIVATE ${KV_WARNINGS})
target_link_libraries(kv-unit-tests PRIVATE kvcore)
set_target_properties(kv-unit-tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${KV_BIN})

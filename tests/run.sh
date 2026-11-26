#!/usr/bin/env bash
# run.sh -- everything that needs no GPU: the unit tests in both configurations, the offline test of the
# model backend (the vocabulary of the model only, no weights) and the end-to-end HTTP API test against
# the fake engine.
#
#   tests/run.sh            unit tests (release and ASan/UBSan), the offline test, and the API test (ASan/UBSan server)
#   tests/run.sh unit       unit tests only, both configurations, and the offline test
#   tests/run.sh api        the API test only
#   tests/run.sh build      build both configurations, run nothing
#
# The real engine on the GPUs is tested separately: tests/run-gpu.sh (one job under the shared lock).
set -eu
cd "$(dirname "$0")/.."
WHAT=${1:-all}
JOBS=${JOBS:-8}

build() {
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKV_SANITIZE=OFF > /dev/null
  cmake --build build -j "$JOBS" > /dev/null
  # the sanitizer build needs no model backend: it is faster to build and loads no CUDA library
  cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DKV_SANITIZE=ON -DKV_WITH_LLAMA=OFF > /dev/null
  cmake --build build-asan -j "$JOBS" > /dev/null
}

case "$WHAT" in
  build) build ;;
  unit)
    build
    echo "== unit tests, release"
    ./bin/kv-unit-tests
    echo "== unit tests, ASan + UBSan"
    ./bin-asan/kv-unit-tests
    echo "== model backend on the vocabulary alone (no weights, no GPU)"
    CUDA_VISIBLE_DEVICES="" ./bin/kv-offline-tests
    ;;
  api)
    echo "== HTTP API test against bin-asan/kv-server (fake engine)"
    KV_SERVER_BIN=bin-asan/kv-server python3 tests/api_test.py
    ;;
  all)
    build
    echo "== unit tests, release"
    ./bin/kv-unit-tests | tail -1
    echo "== unit tests, ASan + UBSan"
    ./bin-asan/kv-unit-tests | tail -1
    echo "== model backend on the vocabulary alone (no weights, no GPU)"
    CUDA_VISIBLE_DEVICES="" ./bin/kv-offline-tests | grep -v "^ok"
    echo "== HTTP API test against bin-asan/kv-server (fake engine)"
    KV_SERVER_BIN=bin-asan/kv-server python3 tests/api_test.py | tail -3
    ;;
  *) echo "usage: tests/run.sh [all|unit|api|build]" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# run-gpu.sh -- Stage 2 on the GPUs: ONE job under the shared lock (flock on .gpu.lock), so that it never
# overlaps the GPU work of the other agents. Nothing in the llama.cpp tree is modified.
#
#   tests/run-gpu.sh smoke     load the model, one turn: the cheap proof that the real engine works
#   tests/run-gpu.sh main      stages (a) to (f): one server with micro-batch 64, restarted once for (d)
#   tests/run-gpu.sh sweep     prompt processing at micro-batch 256 and 512, one server each
#   tests/run-gpu.sh all       smoke, main, sweep, in this order
#
# Each stage leaves its audit trail in results/raw/kv-server/ (kv-<stage>.log/.out/.err/.mon.csv, written
# by bench/gpu-run.sh) and its measurements in results/raw/kv-server/stage2-<stage>.json (written by
# tests/gpu_test.py). The sessions of the run live in /mnt/nvme/optimize/kv-server-data/stage2 (a few GiB
# at most; removed when the job starts).
set -u
ROOT=/home/damz/Optimize
HERE=$ROOT/tools/kv-server
LOCK=$ROOT/.gpu.lock

if [[ "${1:-}" != "--locked" ]]; then
  # compiled before the lock is taken: the build needs no GPU
  cmake -S "$HERE" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release -DKV_SANITIZE=OFF -DKV_WITH_LLAMA=ON > /dev/null
  cmake --build "$HERE/build" -j 8 > /dev/null
  exec flock "$LOCK" "$0" --locked "${1:-all}"
fi
STAGE=${2:-all}

OUT=$ROOT/results/raw/kv-server
DATA=/mnt/nvme/optimize/kv-server-data/stage2
mkdir -p "$OUT"
rm -rf "$DATA"
mkdir -p "$DATA"
export KV_TEST_DATA=$DATA KV_RESULTS=$OUT

run() {
  GPU_RUN_DIR=$OUT "$ROOT/bench/gpu-run.sh" --locked "$@"
}

case "$STAGE" in
  smoke) run kv-smoke python3 tests/gpu_test.py smoke ;;
  main)  run kv-main  python3 tests/gpu_test.py main ;;
  sweep) run kv-sweep python3 tests/gpu_test.py sweep ;;
  all)
    run kv-smoke python3 tests/gpu_test.py smoke
    run kv-main  python3 tests/gpu_test.py main
    run kv-sweep python3 tests/gpu_test.py sweep
    ;;
  *) echo "usage: tests/run-gpu.sh [smoke|main|sweep|all]" >&2; exit 2 ;;
esac

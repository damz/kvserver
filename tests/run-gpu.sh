#!/usr/bin/env bash
# run-gpu.sh -- Stage 2 on the GPUs: ONE job under the shared lock (flock on .gpu.lock), so that it never
# overlaps the GPU work of the other agents. Nothing in the llama.cpp tree is modified.
#
#   tests/run-gpu.sh smoke     load the model, one turn: the cheap proof that the real engine works
#   tests/run-gpu.sh main      stages (a) to (f): one server with micro-batch 64, restarted once for (d)
#   tests/run-gpu.sh sweep     prompt processing at micro-batch 256 and 512, one server each
#   tests/run-gpu.sh all       smoke, main, sweep, in this order
#   tests/run-gpu.sh plain     the two A/B rows with plain contexts that diag does not have: the question of
#                              stage (b) of the first full run (oldq-64: the run that reproduces its 0.588),
#                              and micro-batch 16
#   tests/run-gpu.sh diag2     the A/B test again: with the question of stage (b) of the first full run and at
#                              micro-batch 16 (plain contexts), with --canonical-state on (both questions); one
#                              real turn for the channel parsing; then the full main stage with plain contexts
#   tests/run-gpu.sh final     the full main stage with the default settings (--canonical-state on), and the
#                              A/B test once more with them (the per-turn cost of the state copy is in the timings)
#   tests/run-gpu.sh diag      the A/B test of the after-move differences (tests/gpu_test.py, stage ab):
#                              a never-moved session against one moved through memory and one through disk,
#                              below the sliding window first, then at micro-batches 64 / 256 / 512, then
#                              with --state-moves off; then one clean prompt-processing measurement at 64 and 256
#
# Each stage leaves its audit trail in results/raw/kv-server/ (kv-<stage>.log/.out/.err/.mon.csv, written
# by bench/gpu-run.sh) and its measurements in results/raw/kv-server/stage2-<stage>.json (written by
# tests/gpu_test.py). The sessions of the run live in /mnt/nvme/optimize/kv-server-data/stage2 (a few GiB
# at most; removed when the job starts).
set -u
ROOT=/home/damz/Optimize
HERE=$(cd "$(dirname "$0")/.." && pwd)
LOCK=$ROOT/.gpu.lock

if [[ "${1:-}" != "--locked" ]]; then
  # compiled before the lock is taken: the build needs no GPU
  cmake -S "$HERE" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release -DKV_SANITIZE=OFF -DKV_WITH_LLAMA=ON > /dev/null
  cmake --build "$HERE/build" -j 8 > /dev/null
  exec flock "$LOCK" "$0" --locked "${1:-all}"
fi
STAGE=${2:-all}
cd "$HERE"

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
  diag)
    H="--debug-feed on --debug-verify-state on"
    P="$H --canonical-state off"   # plain contexts: a live session keeps them (--canonical-state is on by default)
    KV_AB_CHARS=2000 KV_AB_TAG=short-64  KV_SERVER_FLAGS="$P --ubatch 64"                run kv-ab-short-64  python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=long-64   KV_SERVER_FLAGS="$P --ubatch 64"                run kv-ab-long-64   python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=long-256  KV_SERVER_FLAGS="$P --ubatch 256"               run kv-ab-long-256  python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=long-512  KV_SERVER_FLAGS="$P --ubatch 512"               run kv-ab-long-512  python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=movesoff  KV_SERVER_FLAGS="$P --ubatch 64 --state-moves off" run kv-ab-movesoff python3 tests/gpu_test.py ab
    KV_SPEED_TAG=64  KV_SERVER_FLAGS="--debug-feed on --ubatch 64"  run kv-speed-64  python3 tests/gpu_test.py speed
    KV_SPEED_TAG=256 KV_SERVER_FLAGS="--debug-feed on --ubatch 256" run kv-speed-256 python3 tests/gpu_test.py speed
    ;;
  diag2)
    H="--debug-feed on --debug-verify-state on"
    OLDQ="Summarize the passage above in one sentence."
    P="$H --canonical-state off"
    KV_AB_CHARS=6000 KV_AB_TAG=oldq-64 KV_AB_QUESTION="$OLDQ" KV_SERVER_FLAGS="$P --ubatch 64" run kv-ab-oldq-64 python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=long-16 KV_SERVER_FLAGS="$P --ubatch 16" run kv-ab-long-16 python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=canon-64 KV_SERVER_FLAGS="$H --ubatch 64 --canonical-state on" run kv-ab-canon-64 python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=canon-oldq KV_AB_QUESTION="$OLDQ" KV_SERVER_FLAGS="$H --ubatch 64 --canonical-state on" run kv-ab-canon-oldq python3 tests/gpu_test.py ab
    KV_CHANNELS_TOKENS=512 KV_SERVER_FLAGS="--debug-feed on" run kv-channels python3 tests/gpu_test.py channels
    KV_SERVER_FLAGS="--canonical-state off" run kv-main python3 tests/gpu_test.py main
    ;;
  plain)
    OLDQ="Summarize the passage above in one sentence."
    P="--debug-feed on --debug-verify-state on --canonical-state off"
    KV_AB_CHARS=6000 KV_AB_TAG=oldq-64 KV_AB_QUESTION="$OLDQ" KV_SERVER_FLAGS="$P --ubatch 64" run kv-ab-oldq-64 python3 tests/gpu_test.py ab
    KV_AB_CHARS=6000 KV_AB_TAG=long-16 KV_SERVER_FLAGS="$P --ubatch 16" run kv-ab-long-16 python3 tests/gpu_test.py ab
    ;;
  final)
    H="--debug-feed on --debug-verify-state on"
    KV_AB_CHARS=6000 KV_AB_TAG=canon-default KV_SERVER_FLAGS="$H" run kv-ab-canon-default python3 tests/gpu_test.py ab
    run kv-main python3 tests/gpu_test.py main
    ;;
  all)
    run kv-smoke python3 tests/gpu_test.py smoke
    run kv-main  python3 tests/gpu_test.py main
    run kv-sweep python3 tests/gpu_test.py sweep
    ;;
  *) echo "usage: tests/run-gpu.sh [smoke|main|sweep|diag|diag2|plain|final|all]" >&2; exit 2 ;;
esac

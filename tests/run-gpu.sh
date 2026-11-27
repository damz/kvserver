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
#   tests/run-gpu.sh agent     what an agent client needs, on the real model (tests/gpu_agent_test.py): the streamed
#                              continuation, tools (several, parallel, nested JSON, the turn after the results),
#                              stop, seed, cancellation, not_resident and context_full
#   tests/run-gpu.sh bench-4k-serial | bench-4k-plain | bench-4k-batching | bench-16k-serial | bench-16k-plain |
#                    bench-16k-batching
#                              throughput of 1, 2 and 4 sessions at a depth of about 4,000 or 16,000 tokens: one
#                              context per session (serial: the default; plain: --canonical-state off), or one
#                              batch for all (--batching on)
#   tests/run-gpu.sh diag      the A/B test of the after-move differences (tests/gpu_test.py, stage ab):
#                              a never-moved session against one moved through memory and one through disk,
#                              below the sliding window first, then at micro-batches 64 / 256 / 512, then
#                              with --state-moves off; then one clean prompt-processing measurement at 64 and 256
#   tests/run-gpu.sh ephemeral the A/B test of an ephemeral turn and of a cancelled one (tests/gpu_test.py, stage
#                              ephemeral), with --fused-visit off and with the default kernels
#   tests/run-gpu.sh resident  --max-resident 1 on the model: the second session is refused and listed, park, promote,
#                              identical replies after the move, growth of the only resident, a replacement session
#                              (one short job; kv-resident.mon.csv has the VRAM over time, so the peak of the growth)
#   tests/run-gpu.sh deep      one job of the fill of a session to 300,000 tokens through the API (gpu_agent_test.py
#                              deep): run it until it reports the measurements at the target; deep-reset starts over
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
if [[ "$STAGE" == deep ]]; then
  DATA=/mnt/nvme/optimize/kv-server-data/deep   # kept from job to job; deep-reset removes it
elif [[ "$STAGE" == deep-copy ]]; then
  DATA=/mnt/nvme/optimize/kv-server-data/deep-p1   # a copy of the session of `deep`, for the measurements of a new build; never removed
fi
mkdir -p "$OUT"
if [[ "$STAGE" == deep-reset ]]; then
  rm -rf /mnt/nvme/optimize/kv-server-data/deep
elif [[ "$STAGE" != deep && "$STAGE" != deep-copy ]]; then
  rm -rf "$DATA"
fi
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
  agent)
    # the stage compares the replies of two sessions: exact only without the fused visit
    KV_SERVER_FLAGS="${KV_SERVER_FLAGS:---fused-visit off}" run kv-agent python3 tests/gpu_agent_test.py agent
    ;;
  v2a)
    # one lock for the three runs at 4,000 tokens (about 7 minutes)
    KV_BENCH_DEPTH=4096 KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-serial   KV_SERVER_FLAGS="" run kv-bench-4k-serial python3 tests/gpu_agent_test.py bench
    KV_BENCH_DEPTH=4096 KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-plain    KV_SERVER_FLAGS="--canonical-state off" run kv-bench-4k-plain python3 tests/gpu_agent_test.py bench
    KV_BENCH_DEPTH=4096 KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-batching KV_SERVER_FLAGS="--batching on --slots 4 --slot-context-tokens 16384" run kv-bench-4k-batching python3 tests/gpu_agent_test.py bench
    ;;
  v2c)
    # the micro-batch: prompt processing against VRAM, one context per session
    KV_BENCH_DEPTH=4096 KV_BENCH_CONTEXT=12288 KV_BENCH_TAG=4k-serial-ub256 KV_SERVER_FLAGS="--ubatch 256" run kv-bench-4k-serial-ub256 python3 tests/gpu_agent_test.py bench
    KV_BENCH_DEPTH=4096 KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-batching-unified KV_SERVER_FLAGS="--batching on --kv-unified on --slots 4 --slot-context-tokens 16384" run kv-bench-4k-batching-unified python3 tests/gpu_agent_test.py bench
    ;;
  v2d)
    # the library alone at a depth of 4,096 tokens: the contexts in turn, one thread each, one batch (streams of their own, one pool)
    B="$HERE/bin/kv-sched-bench --model $ROOT/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf --depth 4096 --tokens 96"
    run sched-rr-1 $B --mode rr --streams 1
    run sched-rr-2 $B --mode rr --streams 2
    run sched-threads-2 $B --mode threads --streams 2
    run sched-threads-4 $B --mode threads --streams 4
    run sched-batch-2 $B --mode batch --streams 2
    run sched-batch-4 $B --mode batch --streams 4
    run sched-batch-2-unified $B --mode batch --streams 2 --kv-unified 1
    run sched-batch-4-unified $B --mode batch --streams 4 --kv-unified 1
    ;;
  v2e)
    # does a context that is created later change what an existing context computes? One stream, 64 tokens;
    # with and without a second context created after 24 steps; then the same without the fused visit
    B="$HERE/bin/kv-sched-bench --model $ROOT/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf --depth 1500 --tokens 64 --mode rr --streams 1"
    run sched-extra-none $B
    run sched-extra-24 $B --extra-at 24
    GGML_CUDA_FUSION_DISABLE=visit run sched-extra-none-novisit $B
    GGML_CUDA_FUSION_DISABLE=visit run sched-extra-24-novisit $B --extra-at 24
    ;;
  v2f)
    # one batch for sequences that do not hold the same number of tokens, and with empty sequences beside them
    B="$HERE/bin/kv-sched-bench --model $ROOT/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf --depth 4096 --tokens 96 --mode batch"
    run sched-batch-2-stagger $B --streams 2 --stagger 700
    run sched-batch-4-stagger $B --streams 4 --stagger 700
    run sched-batch-2-of-4 $B --streams 2 --seqs 4
    run sched-batch-1-of-4 $B --streams 1 --seqs 4
    ;;
  v2g)
    # the main stage twice: with the fused layer visit, and without it
    run kv-main python3 tests/gpu_test.py main
    GGML_CUDA_FUSION_DISABLE=visit run kv-main-novisit python3 tests/gpu_test.py main
    ;;
  v2h)
    # one batch, a stream per sequence, with 16,384 tokens of capacity per sequence as in the server
    B="$HERE/bin/kv-sched-bench --model $ROOT/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf --depth 4096 --tokens 96 --mode batch --ctx 16384"
    run sched-batch-2-ctx16k $B --streams 2 --seqs 4
    run sched-batch-4-ctx16k $B --streams 4
    ;;
  v2i)
    # does a context compute the same in memory that another context used before? One stream, 64 tokens,
    # after a context of the same size held 1,400 other tokens and was freed; with and without the fused visit
    B="$HERE/bin/kv-sched-bench --model $ROOT/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf --depth 1500 --tokens 64 --mode rr --streams 1"
    run sched-warm-none $B
    run sched-warm-1400 $B --warm 1400
    run sched-warm-1400-again $B --warm 1400
    run sched-warm-700 $B --warm 700
    GGML_CUDA_FUSION_DISABLE=visit run sched-warm-1400-novisit $B --warm 1400
    ;;
  v2j)
    # the default server and the server without the fused visit: the main stage, the A/B across tiers, and the speed
    KV_SERVER_FLAGS="--fused-visit off" run kv-main-exact python3 tests/gpu_test.py main
    KV_AB_CHARS=6000 KV_AB_TAG=canon-exact KV_SERVER_FLAGS="--debug-feed on --debug-verify-state on --fused-visit off" run kv-ab-canon-exact python3 tests/gpu_test.py ab
    KV_BENCH_DEPTH=4096 KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-exact KV_SERVER_FLAGS="--fused-visit off" run kv-bench-4k-exact python3 tests/gpu_agent_test.py bench
    KV_BENCH_DEPTH=4096 KV_BENCH_CONTEXT=12288 KV_BENCH_TAG=4k-serial-ub256 KV_SERVER_FLAGS="--ubatch 256" run kv-bench-4k-serial-ub256 python3 tests/gpu_agent_test.py bench
    ;;
  edit)
    # thinking controls, PUT messages, fork: exact comparisons need the kernels without the fused visit
    KV_BENCH_TAG=exact KV_SERVER_FLAGS="--fused-visit off" run kv-edit python3 tests/gpu_agent_test.py edit
    ;;
  editcost)
    # what PUT messages and fork cost at three depths, with checkpoints and without
    KV_BENCH_DEPTH=4096  KV_BENCH_CONTEXT=8192  KV_BENCH_TAG=4k  KV_SERVER_FLAGS="" run kv-editcost-4k python3 tests/gpu_agent_test.py editcost
    KV_BENCH_DEPTH=4096  KV_BENCH_CONTEXT=8192  KV_BENCH_TAG=4k-nocheckpoints  KV_SERVER_FLAGS="--checkpoints 0" run kv-editcost-4k-nocp python3 tests/gpu_agent_test.py editcost
    KV_BENCH_DEPTH=16384 KV_BENCH_CONTEXT=24576 KV_BENCH_TAG=18k KV_SERVER_FLAGS="" run kv-editcost-18k python3 tests/gpu_agent_test.py editcost
    KV_BENCH_DEPTH=16384 KV_BENCH_CONTEXT=24576 KV_BENCH_TAG=18k-nocheckpoints KV_SERVER_FLAGS="--checkpoints 0" run kv-editcost-18k-nocp python3 tests/gpu_agent_test.py editcost
    ;;
  ephemeral)
    # the A/B test of an ephemeral turn: exact kernels, then the default kernels (the fused visit)
    H="--debug-feed on --debug-verify-state on"
    KV_AB_TAG=exact KV_SERVER_FLAGS="$H --fused-visit off" run kv-ephemeral-exact python3 tests/gpu_test.py ephemeral
    KV_AB_TAG=fused KV_SERVER_FLAGS="$H" run kv-ephemeral-fused python3 tests/gpu_test.py ephemeral
    ;;
  ephemeral-fused)
    KV_AB_TAG=fused KV_SERVER_FLAGS="--debug-feed on --debug-verify-state on" run kv-ephemeral-fused python3 tests/gpu_test.py ephemeral
    ;;
  rollback)
    # rollback in place (PUT messages to a boundary, a cancelled prompt) against a session that never had it: exact kernels
    H="--debug-feed on --debug-verify-state on --fused-visit off"
    KV_AB_CHARS=16000 KV_AB_TAG=4k KV_SERVER_FLAGS="$H" run kv-rollback-4k python3 tests/gpu_test.py rollback
    ;;
  rollback-20k)
    KV_AB_CHARS=75000 KV_AB_TAG=20k KV_SERVER_FLAGS="--fused-visit off" run kv-rollback-20k python3 tests/gpu_test.py rollback
    ;;
  resident)
    # --max-resident 1: the second session is refused, a park frees the slot, a promoted session replies like one that never moved
    # (exact kernels), the only resident grows, a replacement takes the slot. Two sessions of 8192 tokens and about ten short turns.
    KV_SERVER_FLAGS="--fused-visit off" run kv-resident python3 tests/gpu_test.py resident
    ;;
  park)
    # park and restore (memory, disk) against a session that never moved, with the snapshot round trip as the canonical state: exact kernels
    H="--debug-feed on --debug-verify-state on --fused-visit off"
    KV_AB_CHARS=6000 KV_AB_TAG=park-1k KV_SERVER_FLAGS="$H" run kv-park-1k python3 tests/gpu_test.py ab
    KV_AB_CHARS=75000 KV_AB_TAG=park-20k KV_SERVER_FLAGS="--debug-feed on --fused-visit off" run kv-park-20k python3 tests/gpu_test.py ab
    ;;
  overhead)
    # the start of a turn by depth (4k, 20k, 100k): KV_OVERHEAD_FLAGS selects the configuration (default: the defaults); model a4-q50
    KV_MODEL=/mnt/nvme/optimize/models/variants/Inkling-2-Mini-a4-q50.gguf KV_BENCH_TAG="${KV_OVERHEAD_TAG:-after}" \
      KV_SERVER_FLAGS="--fused-visit off --max-context-tokens 131072 ${KV_OVERHEAD_FLAGS:-}" run "kv-overhead-${KV_OVERHEAD_TAG:-after}" python3 tests/gpu_agent_test.py overhead
    ;;
  deep)
    # one job of the fill of a session to KV_DEEP_TARGET tokens (default 298000, in a context of 300000), at most KV_DEEP_BUDGET_S of
    # filling per job; run it again until the job reports the measurements at the target
    n=$(ls "$OUT" | grep -c '^kv-deep-.*\.log$')
    KV_MODEL=/mnt/nvme/optimize/models/variants/Inkling-2-Mini-a1-q8.gguf KV_BENCH_TAG=deep \
      KV_DEEP_TARGET="${KV_DEEP_TARGET:-298000}" KV_DEEP_CAPACITIES="${KV_DEEP_CAPACITIES:-100000,200000,300000}" \
      KV_SERVER_FLAGS="--max-context-tokens 400000 --fused-visit off" run "kv-deep-$((n + 1))" timeout -s INT 590 python3 tests/gpu_agent_test.py deep
    ;;
  deep-copy)
    # the measurements at 299,000 tokens of the session that `deep` filled, on a copy of its data directory (the original stays as it is)
    KV_MODEL=/mnt/nvme/optimize/models/variants/Inkling-2-Mini-a1-q8.gguf KV_BENCH_TAG=deep-copy KV_DEEP_TARGET=298000 \
      KV_DEEP_CAPACITIES="100000,200000,300000" KV_SERVER_FLAGS="--max-context-tokens 400000 --fused-visit off" \
      run kv-deep-copy timeout -s INT 590 python3 tests/gpu_agent_test.py deep
    ;;
  deep-reset) ;;
  long-sizes)
    # which context capacities fit beside the q8 model, and what growth costs
    KV_MODEL=/mnt/nvme/optimize/models/variants/Inkling-2-Mini-a1-q8.gguf KV_LONG_PART=sizes KV_BENCH_TAG=sizes \
      KV_SERVER_FLAGS="--max-context-tokens 400000 --fused-visit off" run kv-long-sizes python3 tests/gpu_agent_test.py long
    ;;
  long-deep)
    # one session of KV_LONG_DEPTH tokens (default 150000) in a context of KV_LONG_CONTEXT (default 180000)
    KV_MODEL=/mnt/nvme/optimize/models/variants/Inkling-2-Mini-a1-q8.gguf KV_LONG_PART=deep KV_BENCH_TAG=deep \
      KV_BENCH_DEPTH="${KV_LONG_DEPTH:-150000}" KV_BENCH_CONTEXT="${KV_LONG_CONTEXT:-180000}" \
      KV_SERVER_FLAGS="--max-context-tokens 400000 --fused-visit off" run kv-long-deep python3 tests/gpu_agent_test.py long
    ;;
  editcost60)
    KV_BENCH_DEPTH=52000 KV_BENCH_CONTEXT=65536 KV_BENCH_TAG=60k KV_SERVER_FLAGS="" run kv-editcost-60k python3 tests/gpu_agent_test.py editcost
    ;;
  v2b)
    # one lock for the two runs at 16,000 tokens and the main stage with the default settings (about 12 minutes)
    KV_BENCH_DEPTH=16384 KV_BENCH_CONTEXT=32768 KV_BENCH_TAG=16k-serial   KV_SERVER_FLAGS="" run kv-bench-16k-serial python3 tests/gpu_agent_test.py bench
    KV_BENCH_DEPTH=16384 KV_BENCH_CONTEXT=32768 KV_BENCH_TAG=16k-batching KV_SERVER_FLAGS="--batching on --slots 4 --slot-context-tokens 32768" run kv-bench-16k-batching python3 tests/gpu_agent_test.py bench
    run kv-main python3 tests/gpu_test.py main
    KV_AB_CHARS=6000 KV_AB_TAG=canon-default KV_SERVER_FLAGS="--debug-feed on --debug-verify-state on" run kv-ab-canon-default python3 tests/gpu_test.py ab
    ;;
  bench-4k-serial)    KV_BENCH_DEPTH=4096  KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-serial    KV_SERVER_FLAGS="" run kv-bench-4k-serial python3 tests/gpu_agent_test.py bench ;;
  bench-4k-plain)     KV_BENCH_DEPTH=4096  KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-plain     KV_SERVER_FLAGS="--canonical-state off" run kv-bench-4k-plain python3 tests/gpu_agent_test.py bench ;;
  bench-4k-batching)  KV_BENCH_DEPTH=4096  KV_BENCH_CONTEXT=16384 KV_BENCH_TAG=4k-batching  KV_SERVER_FLAGS="--batching on --slots 4 --slot-context-tokens 16384" run kv-bench-4k-batching python3 tests/gpu_agent_test.py bench ;;
  bench-16k-serial)   KV_BENCH_DEPTH=16384 KV_BENCH_CONTEXT=32768 KV_BENCH_TAG=16k-serial   KV_SERVER_FLAGS="" run kv-bench-16k-serial python3 tests/gpu_agent_test.py bench ;;
  bench-16k-plain)    KV_BENCH_DEPTH=16384 KV_BENCH_CONTEXT=32768 KV_BENCH_TAG=16k-plain    KV_SERVER_FLAGS="--canonical-state off" run kv-bench-16k-plain python3 tests/gpu_agent_test.py bench ;;
  bench-16k-batching) KV_BENCH_DEPTH=16384 KV_BENCH_CONTEXT=32768 KV_BENCH_TAG=16k-batching KV_SERVER_FLAGS="--batching on --slots 4 --slot-context-tokens 32768" run kv-bench-16k-batching python3 tests/gpu_agent_test.py bench ;;
  all)
    run kv-smoke python3 tests/gpu_test.py smoke
    run kv-main  python3 tests/gpu_test.py main
    run kv-sweep python3 tests/gpu_test.py sweep
    ;;
  *) echo "usage: tests/run-gpu.sh [smoke|park|resident|rollback|rollback-20k|overhead|main|sweep|diag|diag2|plain|final|agent|bench-{4k,16k}-{serial,plain,batching}|v2a|v2b|v2c|v2d|v2e|v2f|v2g|v2h|v2i|v2j|edit|editcost|editcost60|long-sizes|long-deep|all]" >&2; exit 2 ;;
esac

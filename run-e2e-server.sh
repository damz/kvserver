#!/usr/bin/env bash
# run-e2e-server.sh <port> - starts kv-server on 127.0.0.1:<port> for end-to-end tests of a client,
# and prints its process id when it answers.
#
# The server runs under bench/gpu-run.sh: it takes the shared GPU lock and HOLDS IT UNTIL IT STOPS.
# No other GPU job of this host runs meanwhile. Stop it with stop-e2e-server.sh <port> as soon as the
# tests are done. It stops by itself after KV_E2E_MAX_SECONDS (default 7200).
#
# Settings: exact replies (--fused-visit off, --canonical-state on), micro-batch 64, contexts up to
# 65,536 tokens, checkpoints on. With these the same conversation gives the same reply at temperature 0
# in any session, after PUT messages and in a fork. Decoding is about 50 tok/s.
#
#   model    KV_E2E_MODEL (default /mnt/nvme/optimize/models/variants/Inkling-2-Mini-a1-q8.gguf)
#   flags    KV_E2E_FLAGS are added at the end (for example "--fused-visit on")
#   data     /mnt/nvme/optimize/kv-server-data/e2e/<port>/data     (sessions survive a restart)
#   logs     /mnt/nvme/optimize/kv-server-data/e2e/<port>/kv-e2e-<port>.err (the server), .out, .log (the wrapper)
#   pid      /mnt/nvme/optimize/kv-server-data/e2e/<port>/server.pid
#
# From another machine: ssh -N -L <port>:127.0.0.1:<port> damz@<this host>
set -euo pipefail

PORT=${1:?usage: run-e2e-server.sh <port>}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=/home/damz/Optimize
DIR=/mnt/nvme/optimize/kv-server-data/e2e/$PORT
MODEL=${KV_E2E_MODEL:-/mnt/nvme/optimize/models/variants/Inkling-2-Mini-a1-q8.gguf}
MAX_SECONDS=${KV_E2E_MAX_SECONDS:-7200}
WAIT_SECONDS=${KV_E2E_WAIT_SECONDS:-1800}
PID_FILE=$DIR/server.pid

mkdir -p "$DIR/data"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "a server already runs on port $PORT: pid $(cat "$PID_FILE")" >&2
    exit 1
fi
rm -f "$PID_FILE"

# shellcheck disable=SC2086
GPU_RUN_DIR=$DIR GPU_RUN_SAMPLER=0 nohup "$ROOT/bench/gpu-run.sh" "kv-e2e-$PORT" \
    timeout -s TERM "$MAX_SECONDS" "$HERE/bin/kv-server" --model "$MODEL" --data "$DIR/data" --host 127.0.0.1 --port "$PORT" \
    --pid-file "$PID_FILE" --fused-visit off --canonical-state on ${KV_E2E_FLAGS:-} \
    > "$DIR/wrapper.out" 2>&1 < /dev/null &
WRAPPER=$!

echo "waiting for the GPU lock and the model (up to $WAIT_SECONDS s); log: $DIR/kv-e2e-$PORT.err" >&2
SECONDS=0
until [[ -f "$PID_FILE" ]] && curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null; do
    if ! kill -0 "$WRAPPER" 2>/dev/null; then
        echo "the server did not start; see $DIR/kv-e2e-$PORT.err and $DIR/kv-e2e-$PORT.log" >&2
        exit 1
    fi
    if (( SECONDS > WAIT_SECONDS )); then
        echo "not ready after $WAIT_SECONDS s (the GPU lock is held by another job?); it keeps waiting in the background" >&2
        exit 2
    fi
    sleep 1
done
cat "$PID_FILE"

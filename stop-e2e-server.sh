#!/usr/bin/env bash
# stop-e2e-server.sh <port> - stops the server that run-e2e-server.sh started on <port> (SIGTERM: turns
# in flight get their grace period, every state goes to disk) and waits until the GPU lock is free again.
# A start that still waits for the GPU lock is cancelled.
set -euo pipefail

PORT=${1:?usage: stop-e2e-server.sh <port>}
DIR=/mnt/nvme/optimize/kv-server-data/e2e/$PORT
PID_FILE=$DIR/server.pid

if [[ ! -f "$PID_FILE" ]]; then
    # a server that still loads its model has no pid file yet: it is found by its command line
    if pkill -TERM -f "[k]v-server .*--port $PORT --pid-file"; then
        echo "the server on port $PORT was still starting; it was stopped"
        exit 0
    fi
    # no server at all: a start that waits for the GPU lock is found by the tag of this port
    if pkill -TERM -f "[g]pu-run.sh --locked kv-e2e-$PORT "; then
        echo "no server was running on port $PORT; the start that waited for the GPU lock was cancelled"
        exit 0
    fi
    echo "no server runs on port $PORT (no $PID_FILE)" >&2
    exit 1
fi
PID=$(cat "$PID_FILE")
kill -TERM "$PID"
SECONDS=0
while kill -0 "$PID" 2>/dev/null; do
    if (( SECONDS > 120 )); then
        echo "pid $PID still runs after 120 s; see $DIR/kv-e2e-$PORT.err" >&2
        exit 1
    fi
    sleep 1
done
echo "stopped pid $PID"

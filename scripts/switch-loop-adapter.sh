#!/bin/sh
set -eu
# Usage:
#   ./scripts/switch-loop-adapter.sh sliderforthewin [passes]
#   ./scripts/switch-loop-adapter.sh 0xbakeer [passes]
#   ./scripts/switch-loop-adapter.sh halofx [passes]
#   ./scripts/switch-loop-adapter.sh xupremix [passes]
#   ./scripts/switch-loop-adapter.sh stock

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8202}"
LOG_FILE="${LOG_FILE:-$REPO_ROOT/server-exl3.log}"
PROFILE="${1:-sliderforthewin}"
PASSES="${2:-}"

# Kill ONLY the llama-server bound to $PORT (never touch other llama-server instances)
old_pid=$(ss -Hltnp "sport = :$PORT" 2>/dev/null | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -n 1 || true)
if [ -n "$old_pid" ] && [ "$(cat "/proc/$old_pid/comm" 2>/dev/null || true)" = "llama-server" ]; then
    kill "$old_pid" 2>/dev/null || true
    sleep 1
fi

if [ -n "$PASSES" ]; then
    export LLAMA_LOOP_PASSES="$PASSES"
fi
export LLAMA_LOOP_PROFILE="$PROFILE"
export HOST PORT

nohup "$SCRIPT_DIR/serve-exl3.sh" -v > "$LOG_FILE" 2>&1 &
PID=$!
echo "Started llama-server PID=$PID port=$PORT profile=$PROFILE passes=${PASSES:-default}"

i=0
while [ "$i" -lt 60 ]; do
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "Server exited prematurely; tail of $LOG_FILE:" >&2
        tail -n 30 "$LOG_FILE" >&2
        exit 1
    fi
    if curl -fsS "http://$HOST:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
        grep "qwen4exp-loop: loaded" "$LOG_FILE" || echo "Stock T=1 mode (no loop adapter)"
        nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader 2>/dev/null || true
        exit 0
    fi
    i=$((i + 1))
    sleep 1
done
echo "Timed out waiting for http://$HOST:$PORT/health" >&2
exit 1

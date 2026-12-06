#!/usr/bin/env bash
# Start Qwen4-35B-A3B (RadixArk NVFP4 + DFlash2 / MTP) on 1x NVIDIA DGX Spark (GB10, sm_121)
# using Basalt v0.7.0+ (c4beef5, native sm_121 CUDA engine).
#
# Usage:
#   ./start.sh                                 # http://127.0.0.1:8000/v1 (DFlash2, int8 KV, 262K ctx, prefill=32768, ple-io=ram)
#   DRAFTER=mtp ./start.sh                     # switch to built-in MTP (--spec 8 + draft vocab)
#   PLE_IO=direct ./start.sh                   # stream PLE table from NVMe instead of pinning 10.7 GiB in RAM
#   CONTEXT=1048576 ./start.sh                 # full 1M native context
#   HOST=0.0.0.0 PORT=8000 ./start.sh          # expose on LAN/Tailscale (no auth — trusted network only!)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$SCRIPT_DIR/venv/bin:$PATH"

BASALT="${BASALT_BIN:-$SCRIPT_DIR/basalt/bin/basalt}"
PACK="${PACK:-$SCRIPT_DIR/Qwen4-35B-A3B-RadixArk-NVFP4.basalt}"
ALIAS="${ALIAS:-Qwen4-35B-A3B-Basalt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
CONTEXT="${CONTEXT:-262144}"
KV="${KV:-int8}"
DRAFTER="${DRAFTER:-dflash2}"
SPEC="${SPEC:-8}"
MAX_RUNNING="${MAX_RUNNING:-16}"
PREFILL="${PREFILL:-32768}"
PLE_IO="${PLE_IO:-ram}"
PIDFILE="$SCRIPT_DIR/logs/basalt.pid"
LOG="$SCRIPT_DIR/logs/serve.log"

mkdir -p "$SCRIPT_DIR/logs"

if [ ! -x "$BASALT" ]; then
  echo "ERROR: basalt binary not found at $BASALT (run ./build.sh first)" >&2
  exit 1
fi
if [ ! -f "$PACK" ]; then
  echo "ERROR: packed model not found at $PACK (run ./build.sh first)" >&2
  exit 1
fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "basalt already running (PID $(cat "$PIDFILE"))"
  exit 0
fi
if ss -tlnH 2>/dev/null | awk '{print $4}' | grep -qE "(^|:)${PORT}$"; then
  echo "ERROR: port $PORT is already in use" >&2
  exit 1
fi

ARGS=(
  serve "$PACK"
  --alias "$ALIAS"
  --host "$HOST"
  --port "$PORT"
  --max-context "$CONTEXT"
  --kv "$KV"
  --drafter "$DRAFTER"
  --max-running "$MAX_RUNNING"
  --prefill "$PREFILL"
  --ple-io "$PLE_IO"
)
[ "$DRAFTER" = "mtp" ] && ARGS+=(--spec "$SPEC")
if [ -n "${EXTRA_ARGS:-}" ]; then
  read -r -a EX <<< "$EXTRA_ARGS"
  ARGS+=(${EX[@]+"${EX[@]}"})
fi

nohup "$BASALT" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "starting basalt (PID $(cat "$PIDFILE"), alias=$ALIAS, drafter=$DRAFTER, kv=$KV, ctx=$CONTEXT, prefill=$PREFILL, ple-io=$PLE_IO) on http://${HOST}:${PORT}/v1 ..."

CHECK_HOST="$HOST"
[ "$CHECK_HOST" = "0.0.0.0" ] && CHECK_HOST="127.0.0.1"
for _ in $(seq 1 180); do
  st="$(curl -sf -m 2 "http://${CHECK_HOST}:${PORT}/v1/models" 2>/dev/null || true)"
  if echo "$st" | grep -q '"loaded"'; then
    echo "ready: http://${HOST}:${PORT}/v1"
    echo "$st"
    exit 0
  fi
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "ERROR: basalt exited during startup:" >&2
    tail -n 40 "$LOG" >&2
    exit 1
  fi
  sleep 1
done

echo "ERROR: timed out waiting for basalt to finish loading" >&2
tail -n 40 "$LOG" >&2
exit 1

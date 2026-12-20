#!/usr/bin/env bash
# Start Qwen4-35B-A3B (Basalt v0.10.0, a4cfc94f, native sm_121 CUDA engine) on 1x NVIDIA DGX Spark (GB10).
#
# Usage:
#   ./start.sh                                 # http://127.0.0.1:8000/v1 (DFlash2, int8 KV, 262K ctx, prefill=32768, ple-io=ram, 8 GiB value cache, vision=dynamic + media-cache)
#   KV=nvfp4 ./start.sh                        # 4-bit NVFP4 KV cache (+500 tok/s cold prefill, 2x smaller KV footprint)
#   PACK_QUANT=mxfp8 ./start.sh                # serve the 57.6 GiB MXFP8 pack (if downloaded via PACK_QUANT=mxfp8 ./build.sh)
#   DRAFTER=mtp ./start.sh                     # switch to built-in MTP (--spec 8 + draft vocab)
#   PLE_IO=direct ./start.sh                   # stream PLE table from NVMe instead of pinning 10.7 GiB in RAM
#   VISION=off ./start.sh                      # disable dynamic vision encoder
#   CONV_CACHE_MIB=0 ./start.sh                # disable RAM conversation prefix cache
#   CONTEXT=1048576 ./start.sh                 # full 1M native context
#   HOST=0.0.0.0 PORT=8000 ./start.sh          # expose on LAN/Tailscale (no auth — trusted network only!)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_DIR="${BASALT_DIR:-$SCRIPT_DIR/basalt}"
BASALT="${BASALT_BIN:-$BASALT_DIR/bin/basalt}"

PACK_QUANT="${PACK_QUANT:-nvfp4}"
if [ -z "${PACK:-}" ]; then
  if [ "$PACK_QUANT" = "mxfp8" ] && [ -e "$SCRIPT_DIR/Qwen4-35B-A3B-MXFP8.basalt" ]; then
    PACK="$SCRIPT_DIR/Qwen4-35B-A3B-MXFP8.basalt"
  elif [ -e "$SCRIPT_DIR/Qwen4-35B-A3B-NVFP4.basalt" ]; then
    PACK="$SCRIPT_DIR/Qwen4-35B-A3B-NVFP4.basalt"
  elif [ -e "$SCRIPT_DIR/Qwen4-35B-A3B-MXFP8.basalt" ]; then
    PACK="$SCRIPT_DIR/Qwen4-35B-A3B-MXFP8.basalt"
  else
    PACK="$SCRIPT_DIR/Qwen4-35B-A3B-RadixArk-NVFP4.basalt"
  fi
fi

ALIAS="${ALIAS:-Qwen4-35B-A3B-Basalt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
CONTEXT="${CONTEXT:-262144}"
KV="${KV:-int8}"
KV_POOL="${KV_POOL:-on}"
DRAFTER="${DRAFTER:-dflash2}"
SPEC="${SPEC:-8}"
MAX_RUNNING="${MAX_RUNNING:-16}"
PREFILL="${PREFILL:-32768}"
PLE_IO="${PLE_IO:-ram}"
CONV_CACHE_MIB="${CONV_CACHE_MIB:-8192}"
CONV_CACHE_EVICTION="${CONV_CACHE_EVICTION:-value}"
PROMPT_CACHE_ROOT="${PROMPT_CACHE_ROOT:-1024}"
VISION="${VISION:-dynamic}"
MEDIA_CACHE="${MEDIA_CACHE:-1}"
PIDFILE="$SCRIPT_DIR/logs/basalt.pid"
LOG="$SCRIPT_DIR/logs/serve.log"

mkdir -p "$SCRIPT_DIR/logs"

if [ ! -x "$BASALT" ]; then
  echo "ERROR: basalt binary not found at $BASALT (run ./build.sh first)" >&2
  exit 1
fi
if [ ! -e "$PACK" ]; then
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
  --prompt-cache-root "$PROMPT_CACHE_ROOT"
)
[ "$KV_POOL" != "on" ] && [ -n "$KV_POOL" ] && ARGS+=(--kv-pool "$KV_POOL")
[ "$DRAFTER" = "mtp" ] && ARGS+=(--spec "$SPEC")
if [ "$CONV_CACHE_MIB" -gt 0 ] 2>/dev/null; then
  ARGS+=(--conversation-cache-mib "$CONV_CACHE_MIB" --conversation-cache-eviction "$CONV_CACHE_EVICTION")
fi
if [ "$VISION" != "off" ] && [ -n "$VISION" ]; then
  ARGS+=(--vision "$VISION")
  if [ "$VISION" = "dynamic" ] && [ "$MEDIA_CACHE" = "1" ]; then
    ARGS+=(--media-cache)
  fi
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
  read -r -a EX <<< "$EXTRA_ARGS"
  ARGS+=(${EX[@]+"${EX[@]}"})
fi

nohup "$BASALT" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "starting basalt ($( "$BASALT" --version 2>/dev/null || echo v0.10.0 ), PID $(cat "$PIDFILE"), alias=$ALIAS, drafter=$DRAFTER, kv=$KV, ctx=$CONTEXT, prefill=$PREFILL, ple-io=$PLE_IO, cache=${CONV_CACHE_MIB}MiB/${CONV_CACHE_EVICTION}, vision=$VISION, media-cache=$MEDIA_CACHE) on http://${HOST}:${PORT}/v1 ..."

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

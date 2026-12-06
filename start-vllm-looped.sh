#!/usr/bin/env bash
# Optional / Experimental (UNTESTED on DGX Spark GB10 here):
# Serve Looped-Qwen4-35B-A3B (T=2 or T=3 recurrent depth + optional LoopCD) on NVIDIA GPU / DGX Spark
# via vLLM (vllm/vllm-openai:qwen4) + Jason Titus's zero-fork vllm_looped_qwen38 plugin.
#
# Why a separate script? Basalt (jesdga95/basalt) does not yet support Looped-Qwen4-35B-A3B
# (tracked upstream at https://github.com/jesdga95/basalt/issues/1512).
#
# Usage:
#   ./start-vllm-looped.sh                             # T=3 pure recurrence on http://127.0.0.1:8000/v1
#   LOOP_PASSES=2 ./start-vllm-looped.sh               # T=2 faster compromise
#   LOOP_CD_OMEGA=0.15 ./start-vllm-looped.sh          # T=3 + LoopCD-Hidden
#   ENGRAM_CPU_OFFLOAD=1 ./start-vllm-looped.sh        # UVA pinned-host PLE offload
#   docker rm -f qwen4-vllm-looped                     # stop container
set -euo pipefail

IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"
CONTAINER="${CONTAINER:-qwen4-vllm-looped}"
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
ALIAS="${ALIAS:-Looped-Qwen4-35B-A3B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
CONTEXT="${CONTEXT:-65536}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
LOOP_CKPT="${LOOP_CKPT:-sliderforthewin/Looped-Qwen4-35B-A3B:ckpt_best_alesha_v3.safetensors}"
LOOP_PASSES="${LOOP_PASSES:-3}"
LOOP_CD_OMEGA="${LOOP_CD_OMEGA:-0.0}"
LOOP_CD_REF="${LOOP_CD_REF:-first}"
ENGRAM_CPU_OFFLOAD="${ENGRAM_CPU_OFFLOAD:-0}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker is required to run $IMAGE" >&2
  exit 1
fi
if ss -tlnH 2>/dev/null | awk '{print $4}' | grep -qE "(^|:)${PORT}$"; then
  echo "ERROR: port $PORT is already in use (stop Basalt with ./stop.sh or pass PORT=...)" >&2
  exit 1
fi
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  echo "ERROR: container '$CONTAINER' already exists (run: docker rm -f $CONTAINER)" >&2
  exit 1
fi

mkdir -p "$HF_CACHE"

ENGRAM_FLAG=""
if [ "$ENGRAM_CPU_OFFLOAD" = "1" ]; then
  ENGRAM_FLAG="--engram-config '{\"cpu_offload\": true}'"
fi

EXTRA_VLLM_ARGS="${EXTRA_ARGS:-}"

CMD=$(cat <<EOF
set -euo pipefail
pip install --no-cache-dir "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"
exec vllm serve "${MODEL}" \
  --served-model-name "${ALIAS}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --additional-config '{"gdn_prefill_backend": "triton"}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len "${CONTEXT}" \
  --hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}' \
  ${ENGRAM_FLAG} \
  ${EXTRA_VLLM_ARGS}
EOF
)

DOCKER_ENV=(
  -e "VLLM_LOOPED_CKPT=${LOOP_CKPT}"
  -e "VLLM_LOOPED_NUM_PASSES=${LOOP_PASSES}"
  -e "VLLM_LOOPED_CD_OMEGA=${LOOP_CD_OMEGA}"
  -e "VLLM_LOOPED_CD_REF=${LOOP_CD_REF}"
)
[ -n "${HF_TOKEN:-}" ] && DOCKER_ENV+=(-e "HF_TOKEN=${HF_TOKEN}")

echo "Starting container '${CONTAINER}' (${IMAGE}) on http://${HOST}:${PORT}/v1"
echo "  model=${MODEL} alias=${ALIAS} loop_passes=${LOOP_PASSES} cd_omega=${LOOP_CD_OMEGA} ctx=${CONTEXT}"

docker run -d \
  --name "$CONTAINER" \
  --gpus all \
  --ipc=host \
  -p "${HOST}:${PORT}:${PORT}" \
  -v "${HF_CACHE}:/root/.cache/huggingface" \
  "${DOCKER_ENV[@]}" \
  --entrypoint bash \
  "$IMAGE" \
  -lc "$CMD"

echo "Container started. Follow logs with: docker logs -f ${CONTAINER}"
echo "Stop cleanly with: docker rm -f ${CONTAINER}"

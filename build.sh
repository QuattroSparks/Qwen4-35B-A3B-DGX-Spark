#!/usr/bin/env bash
# Build Basalt v0.7.0+ (c4beef5, sm_121 / DGX Spark GB10), create its Python venv, download
# RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2, and pack a single
# self-contained one-copy .basalt file (~32.0 GiB) with:
#   - Calibrated RadixArk NVFP4 routed experts (verbatim)
#   - INT8 dense projections (dense_i8) & INT8 output head (head_i8)
#   - FP8 hyper-connections (hc_fp8)
#   - IQ4_NL n-gram PLE table (10.7 GiB — pins cleanly in unified RAM with --ple-io ram)
#   - Embedded RadixArk DFlash2 block drafter + built-in MTP (--spec 8 + draft vocab) + vision mmproj
#
# Tested on: NVIDIA DGX Spark (GB10 sm_121, 128 GB unified LPDDR5X, CUDA 13.0, Ubuntu 24.04 aarch64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_REPO="${BASALT_REPO:-https://github.com/jesdga95/basalt.git}"
BASALT_REF="${BASALT_REF:-c4beef5}"
BASALT_DIR="${BASALT_DIR:-$SCRIPT_DIR/basalt}"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/venv}"
CUDA_ARCH="${CUDA_ARCH:-121}"
PACK="${PACK:-$SCRIPT_DIR/Qwen4-35B-A3B-RadixArk-NVFP4.basalt}"
MODEL_REPO="${MODEL_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}"
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
SKIP_DFLASH2="${SKIP_DFLASH2:-0}"
PLE_Q="${PLE_Q:-iq4_nl}"
WORKERS="${WORKERS:-8}"

if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
  export CUDACXX=/usr/local/cuda/bin/nvcc
fi

echo "==> [1/5] Cloning / updating Basalt ($BASALT_REF) into $BASALT_DIR"
if [ ! -d "$BASALT_DIR/.git" ]; then
  git clone "$BASALT_REPO" "$BASALT_DIR"
fi
git -C "$BASALT_DIR" fetch --all --tags
git -C "$BASALT_DIR" checkout "$BASALT_REF"

echo "==> [2/5] Building Basalt (sm_${CUDA_ARCH}, -DBASALT_MODELS=qwen4exp)"
cmake -S "$BASALT_DIR" -B "$BASALT_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DBASALT_MODELS=qwen4exp
cmake --build "$BASALT_DIR/build" -j"$(nproc)" --target basalt

echo "==> [3/5] Setting up Python venv ($VENV_DIR)"
if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
PIP_INSTALL() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_DIR/bin/python" "$@"
  else
    "$VENV_DIR/bin/pip" install "$@"
  fi
}
PIP_INSTALL -r "$BASALT_DIR/requirements.txt" safetensors ml-dtypes huggingface_hub

echo "==> [4/5] Downloading HuggingFace checkpoints ($MODEL_REPO + $DRAFTER_REPO)"
MODEL_DIR="$("$VENV_DIR/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL_REPO'))
")"
echo "    model snapshot: $MODEL_DIR"

DRAFTER_ARGS=()
if [ "$SKIP_DFLASH2" != "1" ]; then
  DRAFTER_DIR="$("$VENV_DIR/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$DRAFTER_REPO'))
")"
  echo "    dflash2 snapshot: $DRAFTER_DIR"
  DRAFTER_ARGS=(--drafter "$DRAFTER_DIR")
fi

echo "==> [5/5] Packing $PACK (one-copy dense_i8 + hc_fp8 + head_i8 + ple=${PLE_Q})"
TMP_DIR="$SCRIPT_DIR/.pack-tmp"
rm -rf "$TMP_DIR"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

CONV="$BASALT_DIR/tools/convert/convert.py"
PY="$VENV_DIR/bin/python"

"$PY" "$CONV" \
  --checkpoint "$MODEL_DIR" \
  --out "$TMP_DIR/base.basalt" \
  --ple-q "$PLE_Q" \
  --workers "$WORKERS" \
  --name "Qwen4-35B-A3B-Basalt" \
  --force

"$PY" "$CONV" \
  --checkpoint "$MODEL_DIR" \
  --dense-i8 only \
  --splice "$TMP_DIR/base.basalt" \
  --out "$TMP_DIR/i8.basalt" \
  --workers "$WORKERS" \
  --force
rm -f "$TMP_DIR/base.basalt"

"$PY" "$CONV" \
  --checkpoint "$MODEL_DIR" \
  --splice "$TMP_DIR/i8.basalt" \
  --head-i8 \
  --hc-fp8 \
  "${DRAFTER_ARGS[@]}" \
  --out "$TMP_DIR/head.basalt" \
  --workers "$WORKERS" \
  --force
rm -f "$TMP_DIR/i8.basalt"

"$PY" "$CONV" \
  --one-copy \
  --splice "$TMP_DIR/head.basalt" \
  --out "$PACK" \
  --force

echo ""
echo "Done! Packed model: $PACK ($(du -h "$PACK" | awk '{print $1}'))"
echo "Start serving with: ./start.sh"

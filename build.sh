#!/usr/bin/env bash
# Build Basalt v0.6.2 (sm_121 / DGX Spark GB10), create its Python venv, download
# RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2, and pack a single
# self-contained .basalt file with both MTP (+ draft vocab) and DFlash2 drafters.
#
# Tested on: NVIDIA DGX Spark (GB10 sm_121, 128 GB unified LPDDR5X, CUDA 13.0, Ubuntu 24.04 aarch64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_REPO="${BASALT_REPO:-https://github.com/jesdga95/basalt.git}"
BASALT_REF="${BASALT_REF:-8d6b695}"
BASALT_DIR="${BASALT_DIR:-$SCRIPT_DIR/basalt}"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/venv}"
CUDA_ARCH="${CUDA_ARCH:-121}"
PACK="${PACK:-$SCRIPT_DIR/Qwen4-35B-A3B-RadixArk-NVFP4.basalt}"
MODEL_REPO="${MODEL_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}"
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
SKIP_DFLASH2="${SKIP_DFLASH2:-0}"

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

if [ "$SKIP_DFLASH2" != "1" ]; then
  DRAFTER_DIR="$("$VENV_DIR/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$DRAFTER_REPO'))
")"
  echo "    dflash2 snapshot: $DRAFTER_DIR"
fi

echo "==> [5/5] Packing $PACK"
"$VENV_DIR/bin/python" "$BASALT_DIR/tools/convert/convert.py" \
  --checkpoint "$MODEL_DIR" \
  --out "$PACK" \
  --name "Qwen4-35B-A3B-Basalt" \
  --force

if [ "$SKIP_DFLASH2" != "1" ]; then
  mkdir -p "$SCRIPT_DIR/undo"
  "$VENV_DIR/bin/python" "$BASALT_DIR/tools/convert/convert.py" \
    --drafter "$DRAFTER_DIR" \
    --into "$PACK" \
    --undo-dir "$SCRIPT_DIR/undo"
fi

echo ""
echo "Done! Packed model: $PACK ($(du -h "$PACK" | awk '{print $1}'))"
echo "Start serving with: ./start.sh"

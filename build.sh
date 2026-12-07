#!/usr/bin/env bash
# Build Basalt v0.7.1+ (8935b540, sm_121 / DGX Spark GB10), create its Python venv, and
# obtain a self-contained one-copy .basalt file (~32.0 GiB):
#
#   PACK_SOURCE=prebuilt (default):
#     Downloads jesdga/Qwen4-35B-A3B-Basalt (Qwen4-35B-A3B-NVFP4.basalt, 32.0 GiB) —
#     GPTQ error-feedback calibrated NVFP4 experts from BF16, signed least-squares IQ4_NL
#     n-gram PLE table (10.7 GiB), INT8 dense projections (dense_i8), INT8 output head
#     (head_i8), FP8 hyper-connections (hc_fp8), embedded RadixArk DFlash2, built-in MTP
#     (--spec 8 + draft vocab), and vision mmproj. Single download, no local repack wait.
#
#   PACK_SOURCE=radixark (optional):
#     Downloads RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2 and packs
#     locally with dense_i8 + hc_fp8 + head_i8 + --ple-q "${PLE_Q}" (iq4_nl or q8_0).
#
# Tested on: NVIDIA DGX Spark (GB10 sm_121, 128 GB unified LPDDR5X, CUDA 13.0, Ubuntu 24.04 aarch64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_REPO="${BASALT_REPO:-https://github.com/jesdga95/basalt.git}"
BASALT_REF="${BASALT_REF:-8935b540}"
BASALT_DIR="${BASALT_DIR:-$SCRIPT_DIR/basalt}"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/venv}"
CUDA_ARCH="${CUDA_ARCH:-121}"

PACK_SOURCE="${PACK_SOURCE:-prebuilt}"     # prebuilt | radixark
PREBUILT_REPO="${PREBUILT_REPO:-jesdga/Qwen4-35B-A3B-Basalt}"
PREBUILT_FILE="${PREBUILT_FILE:-Qwen4-35B-A3B-NVFP4.basalt}"
MODEL_REPO="${MODEL_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}"
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
SKIP_DFLASH2="${SKIP_DFLASH2:-0}"
PLE_Q="${PLE_Q:-iq4_nl}"                   # iq4_nl (10.7 GiB, fastest) | q8_0 (20.3 GiB)
WORKERS="${WORKERS:-$(nproc)}"

if [ "$PACK_SOURCE" = "prebuilt" ]; then
  PACK="${PACK:-$SCRIPT_DIR/Qwen4-35B-A3B-NVFP4.basalt}"
else
  PACK="${PACK:-$SCRIPT_DIR/Qwen4-35B-A3B-RadixArk-NVFP4.basalt}"
fi

if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
  export CUDACXX=/usr/local/cuda/bin/nvcc
fi

echo "==> [1/4] Cloning / updating Basalt ($BASALT_REF) into $BASALT_DIR"
if [ ! -d "$BASALT_DIR/.git" ]; then
  git clone "$BASALT_REPO" "$BASALT_DIR"
fi
git -C "$BASALT_DIR" fetch --all --tags
git -C "$BASALT_DIR" checkout "$BASALT_REF"

echo "==> [2/4] Building Basalt (sm_${CUDA_ARCH}, -DBASALT_MODELS=qwen4exp)"
cmake -S "$BASALT_DIR" -B "$BASALT_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DBASALT_MODELS=qwen4exp
cmake --build "$BASALT_DIR/build" -j"$(nproc)" --target basalt

echo "==> [3/4] Setting up Python venv ($VENV_DIR)"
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
PIP_INSTALL -r "$BASALT_DIR/requirements.txt" huggingface_hub
if [ "$PACK_SOURCE" != "prebuilt" ]; then
  PIP_INSTALL safetensors ml-dtypes
fi

PY="$VENV_DIR/bin/python"

if [ "$PACK_SOURCE" = "prebuilt" ]; then
  echo "==> [4/4] Downloading prebuilt GPTQ-calibrated NVFP4 pack ($PREBUILT_REPO/$PREBUILT_FILE)"
  if [ "$PLE_Q" != "iq4_nl" ]; then
    echo "NOTE: Prebuilt pack ships with signed least-squares IQ4_NL PLE. To build a Q8_0 PLE pack, run: PACK_SOURCE=radixark PLE_Q=q8_0 ./build.sh"
  fi
  DL_PATH="$("$PY" -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('$PREBUILT_REPO', '$PREBUILT_FILE'))
")"
  ln -sfn "$DL_PATH" "$PACK"
  echo ""
  echo "Done! Linked prebuilt pack: $PACK -> $DL_PATH ($(du -hL "$PACK" | awk '{print $1}'))"
  echo "Start serving with: ./start.sh"
  exit 0
fi

echo "==> [4/4] Downloading $MODEL_REPO + $DRAFTER_REPO and packing $PACK (dense_i8 + hc_fp8 + head_i8 + ple=${PLE_Q})"
MODEL_DIR="$("$PY" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL_REPO'))
")"
echo "    model snapshot: $MODEL_DIR"

DRAFTER_ARGS=()
if [ "$SKIP_DFLASH2" != "1" ]; then
  DRAFTER_DIR="$("$PY" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$DRAFTER_REPO'))
")"
  echo "    dflash2 snapshot: $DRAFTER_DIR"
  DRAFTER_ARGS=(--drafter "$DRAFTER_DIR")
fi

TMP_DIR="$SCRIPT_DIR/.pack-tmp"
rm -rf "$TMP_DIR"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

CONV="$BASALT_DIR/tools/convert/convert.py"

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

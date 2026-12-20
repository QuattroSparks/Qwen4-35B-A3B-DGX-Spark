#!/usr/bin/env bash
# Install Basalt v0.10.0 (a4cfc94f, sm_121 / DGX Spark GB10), sync its locked Python
# environment via uv, and obtain a self-contained one-copy .basalt pack:
#
#   INSTALL_METHOD=release (default):
#     Downloads the official basalt-v0.10.0-linux-arm64.tar.gz release archive (~96 MB,
#     SHA-256 verified, static CUDA runtime, sm_121) and runs `uv sync --locked` (~5 s).
#
#   INSTALL_METHOD=source (optional):
#     Clones jesdga95/basalt @ v0.10.0 (a4cfc94f) and builds -DBASALT_MODELS=qwen4exp
#     natively for sm_121. Set PREFILL_PATCH=1 to apply patches/owen-moe-fused-combine.patch
#     (optional L2 super-slab BF16x2 fused MoE down combine, +169-285 tok/s prefill, KLD 0.009).
#
#   PACK_SOURCE=prebuilt (default):
#     Downloads jesdga/Qwen4-35B-A3B-Basalt:
#       PACK_QUANT=nvfp4 (default): Qwen4-35B-A3B-NVFP4.basalt (32.0 GiB) — GPTQ error-feedback
#         calibrated NVFP4 experts, signed IQ4_NL PLE (10.7 GiB), dense_i8, head_i8, hc_fp8,
#         embedded RadixArk DFlash2, built-in MTP (--spec 8), and vision tower.
#       PACK_QUANT=mxfp8 (optional): Qwen4-35B-A3B-MXFP8.basalt (57.6 GiB) — 8-bit MXFP8
#         experts + Q8_0 dense projections (higher precision, fits 100% in 128 GB Spark RAM).
#
#   PACK_SOURCE=radixark (optional):
#     Downloads RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2 and packs
#     locally with dense_i8 + hc_fp8 + head_i8 + --ple-q "${PLE_Q}" (iq4_nl or q8_0).
#
# Tested on: NVIDIA DGX Spark (GB10 sm_121, 128 GB unified LPDDR5X, CUDA 13.0, Ubuntu 24.04 aarch64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"

BASALT_VERSION="${BASALT_VERSION:-v0.10.0}"
BASALT_REPO="${BASALT_REPO:-https://github.com/jesdga95/basalt.git}"
BASALT_REF="${BASALT_REF:-a4cfc94f}"
BASALT_ARCHIVE_URL="${BASALT_ARCHIVE_URL:-https://github.com/jesdga95/basalt/releases/download/${BASALT_VERSION}/basalt-${BASALT_VERSION}-linux-arm64.tar.gz}"
BASALT_ARCHIVE_SHA256="${BASALT_ARCHIVE_SHA256:-990e5b1fca0d971cc3c59ab9aca50104a191e9641bcc100cc43fb10123e541f7}"

INSTALL_METHOD="${INSTALL_METHOD:-release}"   # release | source
PREFILL_PATCH="${PREFILL_PATCH:-0}"           # 1 = apply patches/owen-moe-fused-combine.patch (source only)
BASALT_DIR="${BASALT_DIR:-$SCRIPT_DIR/basalt}"
CUDA_ARCH="${CUDA_ARCH:-121}"

PACK_SOURCE="${PACK_SOURCE:-prebuilt}"        # prebuilt | radixark
PACK_QUANT="${PACK_QUANT:-nvfp4}"             # nvfp4 | mxfp8 (prebuilt only)
PREBUILT_REPO="${PREBUILT_REPO:-jesdga/Qwen4-35B-A3B-Basalt}"
if [ -z "${PREBUILT_FILE:-}" ]; then
  case "$PACK_QUANT" in
    nvfp4) PREBUILT_FILE="Qwen4-35B-A3B-NVFP4.basalt" ;;
    mxfp8) PREBUILT_FILE="Qwen4-35B-A3B-MXFP8.basalt" ;;
    *) echo "ERROR: unsupported PACK_QUANT='$PACK_QUANT' (expected nvfp4 or mxfp8)" >&2; exit 1 ;;
  esac
fi
MODEL_REPO="${MODEL_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}"
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
SKIP_DFLASH2="${SKIP_DFLASH2:-0}"
PLE_Q="${PLE_Q:-iq4_nl}"                      # iq4_nl (10.7 GiB, fastest) | q8_0 (20.3 GiB)
WORKERS="${WORKERS:-$(nproc)}"

if [ "$PACK_SOURCE" = "prebuilt" ]; then
  PACK="${PACK:-$SCRIPT_DIR/$PREBUILT_FILE}"
else
  PACK="${PACK:-$SCRIPT_DIR/Qwen4-35B-A3B-RadixArk-NVFP4.basalt}"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv (required by Basalt v0.10.0 pyproject.toml/uv.lock)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ "$INSTALL_METHOD" = "release" ]; then
  if [ "$PREFILL_PATCH" = "1" ]; then
    echo "ERROR: PREFILL_PATCH=1 requires INSTALL_METHOD=source" >&2
    exit 1
  fi
  echo "==> [1/3] Downloading official Basalt ${BASALT_VERSION} Arm64 release archive"
  mkdir -p "$SCRIPT_DIR/downloads"
  ARCHIVE="$SCRIPT_DIR/downloads/basalt-${BASALT_VERSION}-linux-arm64.tar.gz"
  if [ ! -f "$ARCHIVE" ]; then
    curl -fL --retry 3 -o "$ARCHIVE.tmp" "$BASALT_ARCHIVE_URL"
    mv "$ARCHIVE.tmp" "$ARCHIVE"
  fi
  if [ -n "$BASALT_ARCHIVE_SHA256" ]; then
    ACTUAL_SHA="$(sha256sum "$ARCHIVE" | awk '{print $1}')"
    if [ "$ACTUAL_SHA" != "$BASALT_ARCHIVE_SHA256" ]; then
      echo "ERROR: SHA-256 mismatch on $ARCHIVE (got $ACTUAL_SHA, expected $BASALT_ARCHIVE_SHA256)" >&2
      exit 1
    fi
    echo "    SHA-256 verified: $ACTUAL_SHA"
  fi
  STAGE_DIR="$SCRIPT_DIR/.basalt-release-tmp"
  rm -rf "$STAGE_DIR"
  mkdir -p "$STAGE_DIR"
  tar -xzf "$ARCHIVE" -C "$STAGE_DIR"
  EXTRACTED="$(find "$STAGE_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  if [ -d "$BASALT_DIR" ] && [ ! -d "$BASALT_DIR/.git" ]; then
    rm -rf "$BASALT_DIR"
  elif [ -d "$BASALT_DIR/.git" ]; then
    echo "    Moving previous git checkout at $BASALT_DIR -> ${BASALT_DIR}.prev"
    rm -rf "${BASALT_DIR}.prev"
    mv "$BASALT_DIR" "${BASALT_DIR}.prev"
  fi
  mv "$EXTRACTED" "$BASALT_DIR"
  rm -rf "$STAGE_DIR"
elif [ "$INSTALL_METHOD" = "source" ]; then
  if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
    export CUDACXX=/usr/local/cuda/bin/nvcc
  fi
  echo "==> [1/3] Cloning / updating Basalt (${BASALT_VERSION} / ${BASALT_REF}) and compiling for sm_${CUDA_ARCH}"
  if [ -d "$BASALT_DIR" ] && [ ! -d "$BASALT_DIR/.git" ]; then
    rm -rf "$BASALT_DIR"
  fi
  if [ ! -d "$BASALT_DIR/.git" ]; then
    git clone "$BASALT_REPO" "$BASALT_DIR"
  fi
  git -C "$BASALT_DIR" fetch --all --tags
  git -C "$BASALT_DIR" checkout --force "$BASALT_REF"
  if [ "$PREFILL_PATCH" = "1" ]; then
    PATCH_FILE="$SCRIPT_DIR/patches/owen-moe-fused-combine.patch"
    if [ ! -f "$PATCH_FILE" ]; then
      echo "ERROR: patch not found at $PATCH_FILE" >&2
      exit 1
    fi
    echo "    Applying optional prefill patch: $PATCH_FILE"
    git -C "$BASALT_DIR" apply "$PATCH_FILE"
  fi
  cmake -S "$BASALT_DIR" -B "$BASALT_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DBASALT_MODELS=qwen4exp \
    -DBASALT_PYTHON_ENV=OFF
  cmake --build "$BASALT_DIR/build" -j"$(nproc)" --target basalt
else
  echo "ERROR: unsupported INSTALL_METHOD='$INSTALL_METHOD' (expected release or source)" >&2
  exit 1
fi

echo "==> [2/3] Syncing locked Basalt Python environment (uv sync --locked) & running basalt doctor"
(cd "$BASALT_DIR" && uv sync --locked)
"$BASALT_DIR/bin/basalt" doctor

if [ "$PACK_SOURCE" = "prebuilt" ]; then
  if [ -e "$PACK" ] && [ "${FORCE_DOWNLOAD:-0}" != "1" ]; then
    echo "==> [3/3] Prebuilt pack already present: $PACK ($(du -hL "$PACK" | awk '{print $1}')) (set FORCE_DOWNLOAD=1 to re-fetch)"
    echo ""
    echo "Done! Basalt ${BASALT_VERSION} (${INSTALL_METHOD}) + pack: $PACK"
    echo "Start serving with: ./start.sh"
    exit 0
  fi
  echo "==> [3/3] Downloading prebuilt pack ($PREBUILT_REPO/$PREBUILT_FILE)"
  if [ "$PLE_Q" != "iq4_nl" ]; then
    echo "NOTE: Prebuilt pack ships with signed least-squares IQ4_NL PLE. To build a Q8_0 PLE pack, run: PACK_SOURCE=radixark PLE_Q=q8_0 ./build.sh"
  fi
  DL_PATH="$(uv run --no-project --with huggingface_hub python -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('$PREBUILT_REPO', '$PREBUILT_FILE'))
")"
  ln -sfn "$DL_PATH" "$PACK"
  echo ""
  echo "Done! Basalt ${BASALT_VERSION} (${INSTALL_METHOD}) + pack: $PACK -> $DL_PATH ($(du -hL "$PACK" | awk '{print $1}'))"
  echo "Start serving with: ./start.sh"
  exit 0
fi

echo "==> [3/3] Downloading $MODEL_REPO + $DRAFTER_REPO and packing $PACK (dense_i8 + hc_fp8 + head_i8 + ple=${PLE_Q})"
MODEL_DIR="$(uv run --no-project --with huggingface_hub python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL_REPO'))
")"
echo "    model snapshot: $MODEL_DIR"

DRAFTER_ARGS=()
if [ "$SKIP_DFLASH2" != "1" ]; then
  DRAFTER_DIR="$(uv run --no-project --with huggingface_hub python -c "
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
if [ ! -f "$CONV" ]; then
  echo "ERROR: convert.py not found in $BASALT_DIR (PACK_SOURCE=radixark requires INSTALL_METHOD=source)" >&2
  exit 1
fi
PY="$BASALT_DIR/.venv/bin/python"
uv pip install --python "$PY" safetensors ml-dtypes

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

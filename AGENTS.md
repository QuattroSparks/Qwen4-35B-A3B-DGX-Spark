# AGENTS.md — Automated Installation & Operations Runbook

This file is written for AI coding agents (Claude Code, Codex, `pi`, Antigravity, etc.) pointed at this repository to install and verify **Qwen4-35B-A3B** (`jesdga/Qwen4-35B-A3B-Basalt` prebuilt GPTQ NVFP4 or optional MXFP8 / local RadixArk repack, with embedded `RadixArk/Qwen4-35B-A3B-Dflash2`, `MTP --spec 8`, and dynamic vision) on **1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)** using **Basalt `v0.10.0` (`a4cfc94f`)**.

## One-Shot Agent Execution Checklist

Execute these steps in order and stop immediately if any check fails:

### Step 1 — Preflight Hardware & Toolchain Check
Verify you are on an NVIDIA DGX Spark (or compatible `sm_121` Linux host) with enough free disk and memory:
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader   # expect GB10, 12.1
python3 --version                                               # expect 3.12+ (uv manages Basalt's locked Python)
df -h .                                                         # need >= 40 GB free (NVFP4 default), >= 65 GB (MXFP8), or >= 95 GB (PACK_SOURCE=radixark)
free -h                                                         # expect >= 55 GiB available RAM
```
If building from source (`INSTALL_METHOD=source`), also verify `nvcc --version` (CUDA 13.0+) and `cmake --version` (3.28+).

If port `8000` is already in use (`ss -tlnH | grep ':8000'`), either stop the previous service (ask the user first!) or pass `PORT=8012` to `./start.sh`.

### Step 2 — Install Basalt `v0.10.0` & Fetch `.basalt` Pack
```bash
./build.sh
```
What `./build.sh` does automatically (idempotent):
1. Installs `uv` if missing (`~/.local/bin/uv`), required by Basalt `v0.10.0`'s `pyproject.toml`/`uv.lock`.
2. By default (`INSTALL_METHOD=release`), downloads the official `basalt-v0.10.0-linux-arm64.tar.gz` release archive (~96 MB, static CUDA runtime, `sm_121`), verifies its SHA-256 (`990e5b1fca0d971cc3c59ab9aca50104a191e9641bcc100cc43fb10123e541f7`), and extracts it to `./basalt`.
   - Optional source build: `INSTALL_METHOD=source ./build.sh` clones `jesdga95/basalt` @ `a4cfc94f` and compiles `-DBASALT_MODELS=qwen4exp` for `sm_121`.
   - Optional prefill patch (source only): `INSTALL_METHOD=source PREFILL_PATCH=1 ./build.sh` applies `patches/owen-moe-fused-combine.patch` (L2 super-slab BF16x2 fused MoE down combine; opt-in at runtime with `BASALT_FUSED_MOE_COMBINE=bf16`).
3. Runs `uv sync --locked` inside `./basalt` and verifies the host with `./basalt/bin/basalt doctor`.
4. By default (`PACK_SOURCE=prebuilt`, `PACK_QUANT=nvfp4`), downloads `jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`, **32.0 GiB** GPTQ error-feedback calibrated NVFP4 + signed least-squares `IQ4_NL` PLE + `dense_i8` + `hc_fp8` + `head_i8` + embedded DFlash2 + MTP + vision) and symlinks it to `./Qwen4-35B-A3B-NVFP4.basalt` (skipped if already present; pass `FORCE_DOWNLOAD=1` to re-fetch).
   - Optional 8-bit prebuilt pack: `PACK_QUANT=mxfp8 ./build.sh` fetches `Qwen4-35B-A3B-MXFP8.basalt` (**57.6 GiB**, MXFP8 routed experts + `Q8_0` dense projections + `Q8_0` PLE).
   - Optional local pack from RadixArk (requires `INSTALL_METHOD=source`): `INSTALL_METHOD=source PACK_SOURCE=radixark ./build.sh` (or add `PLE_Q=q8_0` for a 20.3 GiB 8-bit PLE table).

### Step 3 — Start the Server
```bash
./start.sh
```
Defaults:
- `HOST=127.0.0.1` (loopback only — safe default), `PORT=8000`
- `DRAFTER=dflash2` (embedded RadixArk DFlash2 block drafter — fastest prefill & decode on GB10)
- `PREFILL=32768`, `PLE_IO=ram` (dedicated prompt buffers + GPU-driver hugepage-pinned `IQ4_NL` PLE table; no `mlock` limit issues)
- `KV=int8`, `KV_POOL=on`, `CONTEXT=262144`, `MAX_RUNNING=16`
- `CONV_CACHE_MIB=8192`, `CONV_CACHE_EVICTION=value`, `PROMPT_CACHE_ROOT=1024` (page-locked value-evicted RAM prefix cache)
- `VISION=dynamic`, `MEDIA_CACHE=1` (multimodal image/video support with zero idle VRAM overhead and media cache)
- Optional overrides:
  - `KV=nvfp4 ./start.sh` (4-bit NVFP4 KV cache: **7,484–7,747 tok/s** cold prefill 8K–64K, 28.6 GiB max elastic KV pool for 4.19M slots vs 47.3 GiB for `int8`)
  - `PACK_QUANT=mxfp8 ./start.sh` (serve the 57.6 GiB MXFP8 pack if downloaded)
  - `BASALT_FUSED_MOE_COMBINE=bf16 ./start.sh` (enable the optional fused MoE combine kernel when built with `INSTALL_METHOD=source PREFILL_PATCH=1`)
  - `DRAFTER=mtp ./start.sh` (built-in MTP `--spec 8` + mapped draft vocab)
  - `PLE_IO=direct ./start.sh` (stream PLE from NVMe instead of pinning 10.7 GiB in RAM)
  - `VISION=off ./start.sh` (disable vision encoder)
  - `CONV_CACHE_MIB=0 ./start.sh` (disable RAM conversation cache)
  - `CONTEXT=1048576 ./start.sh` (full 1M native context)
  - `EXTRA_ARGS="--reasoning-budget-tokens 8000" ./start.sh` (hard server-side thinking cap per turn)

### Step 4 — Verify Health, Generation & Reasoning Usage
```bash
# 1. Model loaded check (must show "loaded", kv format, and image/video modalities when VISION=dynamic)
curl -sf http://127.0.0.1:8000/v1/models

# 2. Live completion with official Qwen4 model-card sampling (check completion_tokens_details.reasoning_tokens)
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-Basalt",
    "messages": [{"role": "user", "content": "Reply with BASALT_OK only."}],
    "max_tokens": 128,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "reasoning_effort": "low"
  }'

# 3. Non-thinking greedy JSON check (zero reasoning_tokens)
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-Basalt",
    "messages": [{"role": "user", "content": "Reply ONLY with JSON: {\"ok\": true}"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "reasoning_effort": "none"
  }'
```
Report the server URL (`http://127.0.0.1:8000/v1`), model ID (`Qwen4-35B-A3B-Basalt`), active KV cache & drafter, and log path (`logs/serve.log`) back to the user.

### Step 5 — Stop Cleanly
```bash
./stop.sh
```

## Model-Card Sampling & Reasoning Parameters

Always configure general clients with Qwen4-35B-A3B's official `generation_config.json` parameters:
- `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`
- OpenAI `reasoning_effort`: `"none"` (off), `"low"`, `"high"`, `"xhigh"` (or `chat_template_kwargs.enable_thinking: false` for deterministic non-thinking JSON extraction at `temperature = 0.0`)
- Basalt renders chats natively via `encoding_qwen4.py` and exposes both OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) APIs on the same port.

## Tested vs. Untested Configurations

- **Tested**: 1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory, Ubuntu 24.04 aarch64, CUDA 13.x), Basalt `v0.10.0` (`a4cfc94f`, both official `linux-arm64` release tarball and `INSTALL_METHOD=source` with optional `patches/owen-moe-fused-combine.patch`), `jesdga/Qwen4-35B-A3B-Basalt` NVFP4 (32.0 GiB), both `--kv int8` and `--kv nvfp4`, `--max-context 262144`, `--max-running 16`, `--prefill 32768`, `--ple-io ram`, `--conversation-cache-mib 8192 --conversation-cache-eviction value --prompt-cache-root 1024`, `--vision dynamic --media-cache`, and `--drafter dflash2` (plus historical `v0.7.1+` verification of `PACK_SOURCE=radixark`, `PLE_Q=q8_0`, `--prefill 65536`, `DRAFTER=mtp --spec 8`, and 128K–229K cold prefill).
- **Untested here** (supported upstream by Basalt, not benchmarked in this repo):
  - `PACK_QUANT=mxfp8` (`Qwen4-35B-A3B-MXFP8.basalt`, 57.6 GiB) live SparkDash throughput run on DGX Spark
  - `CONTEXT=1048576` under heavy multi-stream load
  - Video input (`--video-max-tokens`)
  - Multi-GPU / discrete RTX 50-series cards

## Security & Privacy Rules

- Keep default bind host at `127.0.0.1`. Do **not** expose `HOST=0.0.0.0` unless the user explicitly asks and understands there is no authentication unless `--api-key` is passed.
- Never commit personal paths, private IPs, SSH hostnames, API keys, credentials, or patient data.
- Never add AI co-author trailers or attribution to git commits.

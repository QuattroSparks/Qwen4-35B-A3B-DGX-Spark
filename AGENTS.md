# AGENTS.md — Automated Installation & Operations Runbook

This file is written for AI coding agents (Claude Code, Codex, `pi`, Antigravity, etc.) pointed at this repository to install and verify **Qwen4-35B-A3B** (`jesdga/Qwen4-35B-A3B-Basalt` prebuilt GPTQ NVFP4 or optional local `RadixArk/Qwen4-35B-A3B-NVFP4` repack, with embedded `RadixArk/Qwen4-35B-A3B-Dflash2`, `MTP --spec 8`, and dynamic vision) on **1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)** using **Basalt `v0.7.1+` (`8935b540`)**.

## One-Shot Agent Execution Checklist

Execute these steps in order and stop immediately if any check fails:

### Step 1 — Preflight Hardware & Toolchain Check
Verify you are on an NVIDIA DGX Spark (or compatible `sm_121` Linux host) with enough free disk and memory:
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader   # expect GB10, 12.1
nvcc --version                                                  # expect CUDA 13.0+
cmake --version                                                 # expect 3.28+
python3 --version                                               # expect 3.12+
df -h .                                                         # need >= 40 GB free (prebuilt default) or >= 95 GB (PACK_SOURCE=radixark)
free -h                                                         # expect >= 35 GiB available RAM
```
If port `8000` is already in use (`ss -tlnH | grep ':8000'`), either stop the previous service (ask the user first!) or pass `PORT=8012` to `./start.sh`.

### Step 2 — Build Basalt & Fetch `.basalt` Pack
```bash
./build.sh
```
What `./build.sh` does automatically (idempotent):
1. Clones `https://github.com/jesdga95/basalt.git` pinned to tested commit `8935b540` (`v0.7.1+`).
2. Compiles `basalt/bin/basalt` natively for `sm_121` (`-DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=qwen4exp`).
3. Creates `./venv` and installs `basalt/requirements.txt` + `huggingface_hub` (uses `uv` if present, else `pip`).
4. By default (`PACK_SOURCE=prebuilt`), downloads `jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`, **32.0 GiB** GPTQ error-feedback calibrated NVFP4 + signed least-squares `IQ4_NL` PLE + `dense_i8` + `hc_fp8` + `head_i8` + embedded DFlash2 + MTP + vision) and symlinks it to `./Qwen4-35B-A3B-NVFP4.basalt`.
   - Optional local pack from RadixArk: `PACK_SOURCE=radixark ./build.sh` (or `PACK_SOURCE=radixark PLE_Q=q8_0 ./build.sh` for a 20.3 GiB 8-bit PLE table).

### Step 3 — Start the Server
```bash
./start.sh
```
Defaults:
- `HOST=127.0.0.1` (loopback only — safe default), `PORT=8000`
- `DRAFTER=dflash2` (embedded RadixArk DFlash2 block drafter — fastest prefill & decode on GB10)
- `PREFILL=32768`, `PLE_IO=ram` (dedicated prompt buffers + GPU-driver hugepage-pinned `IQ4_NL` PLE table; no `mlock` limit issues)
- `KV=int8`, `CONTEXT=262144`, `MAX_RUNNING=16`
- `CONV_CACHE_MIB=8192`, `CONV_CACHE_EVICTION=value`, `PROMPT_CACHE_ROOT=1024` (value-evicted RAM prefix cache)
- `VISION=dynamic` (multimodal image/video support with zero idle VRAM overhead)
- Optional overrides:
  - `DRAFTER=mtp ./start.sh` (built-in MTP `--spec 8` + mapped draft vocab)
  - `PLE_IO=direct ./start.sh` (stream PLE from NVMe instead of pinning 10.7 GiB in RAM)
  - `VISION=off ./start.sh` (disable vision encoder)
  - `CONV_CACHE_MIB=0 ./start.sh` (disable RAM conversation cache)
  - `CONTEXT=1048576 ./start.sh` (full 1M native context)
  - `EXTRA_ARGS="--reasoning-budget-tokens 8000" ./start.sh` (hard server-side thinking cap per turn)

### Step 4 — Verify Health, Generation, Reasoning Usage & Tool Calling
```bash
# 1. Model loaded check (must show "loaded" and image/video modalities when VISION=dynamic)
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
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```
Report the server URL (`http://127.0.0.1:8000/v1`), model ID (`Qwen4-35B-A3B-Basalt`), active drafter, and log path (`logs/serve.log`) back to the user.

### Step 5 — Stop Cleanly
```bash
./stop.sh
```

## Model-Card Sampling & Reasoning Parameters

Always configure general clients with Qwen4-35B-A3B's official `generation_config.json` parameters:
- `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`
- OpenAI `reasoning_effort`: `"none"` (off), `"low"`, `"high"`, `"xhigh"` (or `chat_template_kwargs.enable_thinking: false` for deterministic non-thinking JSON extraction at `temperature = 0.0`)
- Basalt renders chats natively via `encoding_qwen4.py` and exposes both OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic APIs on the same port.

## Tested vs. Untested Configurations

- **Tested**: 1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory, Ubuntu 24.04 aarch64, CUDA 13.0, GCC 13.3, CMake 3.28.3), Basalt `v0.7.1+` (`8935b540`), both `jesdga/Qwen4-35B-A3B-Basalt` (prebuilt GPTQ NVFP4 + signed `IQ4_NL`) and `RadixArk/Qwen4-35B-A3B-NVFP4` (`IQ4_NL` and `Q8_0` PLE), `--kv int8`, `--max-context 262144`, `--max-running 16`, `--prefill 32768` & `65536`, `--ple-io ram`, `--conversation-cache-mib 8192 --conversation-cache-eviction value --prompt-cache-root 1024`, `--vision dynamic` (static image verified live), `tool_choice="required"`, `reasoning_tokens` usage, and both `--drafter dflash2` and `--drafter mtp --spec 8`.
- **Untested here** (supported upstream by Basalt, not benchmarked in this repo):
  - `CONTEXT=1048576` under heavy multi-stream load
  - Video input (`--video-max-tokens`)
  - Multi-GPU / discrete RTX 50-series cards

## Security & Privacy Rules

- Keep default bind host at `127.0.0.1`. Do **not** expose `HOST=0.0.0.0` unless the user explicitly asks and understands there is no authentication unless `--api-key` is passed.
- Never commit personal paths, private IPs, SSH hostnames, API keys, credentials, or patient data.
- Never add AI co-author trailers or attribution to git commits.

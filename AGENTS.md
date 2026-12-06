# AGENTS.md — Automated Installation & Operations Runbook

This file is written for AI coding agents (Claude Code, Codex, `pi`, Antigravity, etc.) pointed at this repository to install and verify **Qwen4-35B-A3B** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `MTP --spec 8` and embedded `RadixArk/Qwen4-35B-A3B-Dflash2`) on **1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)** using **Basalt `v0.6.2`**.

## One-Shot Agent Execution Checklist

Execute these steps in order and stop immediately if any check fails:

### Step 1 — Preflight Hardware & Toolchain Check
Verify you are on an NVIDIA DGX Spark (or compatible `sm_121` Linux host) with enough free disk and memory:
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader   # expect GB10, 12.1
nvcc --version                                                  # expect CUDA 13.0+
cmake --version                                                 # expect 3.28+
python3 --version                                               # expect 3.12+
df -h .                                                         # need >= 95 GB free during download+pack (~44 GB after)
free -h                                                         # expect >= 30 GiB available RAM
```
If port `8000` is already in use (`ss -tlnH | grep ':8000'`), either stop the previous service (ask the user first!) or pass `PORT=8012` to `./start.sh`.

### Step 2 — Build Basalt, Download Checkpoints & Pack `.basalt`
```bash
./build.sh
```
What `./build.sh` does automatically (idempotent):
1. Clones `https://github.com/jesdga95/basalt.git` pinned to tested commit `8d6b695` (`v0.6.2`).
2. Compiles `basalt/bin/basalt` natively for `sm_121` (`-DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=qwen4exp`).
3. Creates `./venv` and installs `basalt/requirements.txt` + `safetensors`, `ml-dtypes`, `huggingface_hub` (uses `uv` if present, else `pip`).
4. Downloads `RadixArk/Qwen4-35B-A3B-NVFP4` (~47 GB) and `RadixArk/Qwen4-35B-A3B-Dflash2` (~0.8 GB) via HuggingFace cache.
5. Packs `Qwen4-35B-A3B-RadixArk-NVFP4.basalt` (~44 GB) with RadixArk's NVFP4 routed experts verbatim, Q6_K/Q8_0 dense & 248K `lm_head`, Q8_0 PLE, vision `mmproj`, MTP + `mtp/draft_vocab`, and embedded DFlash2.

### Step 3 — Start the Server
```bash
./start.sh
```
Defaults:
- `HOST=127.0.0.1` (loopback only — safe default), `PORT=8000`
- `DRAFTER=mtp` (`--spec 8` + pruned draft vocab; fastest on GB10 for prose, code & reasoning)
- `KV=int8`, `CONTEXT=262144`, `MAX_RUNNING=16`
- Optional overrides:
  - `DRAFTER=dflash2 ./start.sh` (embedded RadixArk DFlash2 block drafter — faster on rigid JSON/structured output)
  - `CONTEXT=1048576 ./start.sh` (full 1M native context)
  - `EXTRA_ARGS="--reasoning-budget-tokens 8000" ./start.sh` (hard server-side thinking cap per turn)
  - `EXTRA_ARGS="--vision dynamic" ./start.sh` (enable multimodal image/video input)

### Step 4 — Verify Health, Generation & Tool Calling
```bash
# 1. Model loaded check (must show "loaded")
curl -sf http://127.0.0.1:8000/v1/models

# 2. Live completion with official Qwen4 model-card sampling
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
```
Report the server URL (`http://127.0.0.1:8000/v1`), model ID (`Qwen4-35B-A3B-Basalt`), active drafter, and log path (`logs/serve.log`) back to the user.

### Step 5 — Stop Cleanly
```bash
./stop.sh
```

## Model-Card Sampling & Reasoning Parameters

Always configure clients with Qwen4-35B-A3B's official `generation_config.json` parameters:
- `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`
- OpenAI `reasoning_effort`: `"none"` (off), `"low"`, `"high"`, `"xhigh"`
- Basalt renders chats natively via `encoding_qwen4.py` and exposes both OpenAI (`/v1/chat/completions`) and Anthropic APIs on the same port.

## Tested vs. Untested Configurations

- **Tested**: 1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory, Ubuntu 24.04 aarch64, CUDA 13.0, GCC 13.3, CMake 3.28.3), Basalt `v0.6.2` (`8d6b695`), `--kv int8`, `--max-context 262144`, `--max-running 16`, both `--drafter mtp --spec 8` and `--drafter dflash2`.
- **Untested here** (supported upstream by Basalt, not benchmarked in this repo):
  - `CONTEXT=1048576` under heavy multi-stream load
  - `--vision dynamic` image/video workloads
  - `--ple-io ram` (pinning the Q8_0 PLE table in unified RAM instead of direct NVMe I/O)
  - Multi-GPU / discrete RTX 50-series cards
  - Optional [`start-vllm-looped.sh`](start-vllm-looped.sh) (`sliderforthewin/Looped-Qwen4-35B-A3B` via `vllm/vllm-openai:qwen4` + `vllm_looped_qwen38`): provided as an untested experimental launcher for recurrent-depth `T=2`/`T=3` (+ optional `LoopCD`) reasoning while Basalt native loop support is tracked upstream in [`jesdga95/basalt#1512`](https://github.com/jesdga95/basalt/issues/1512). Do **not** pass `--loop-adapter` to `basalt serve`.

## Security & Privacy Rules

- Keep default bind host at `127.0.0.1`. Do **not** expose `HOST=0.0.0.0` unless the user explicitly asks and understands there is no authentication unless `--api-key` is passed.
- Never commit personal paths, private IPs, SSH hostnames, API keys, credentials, or patient data.
- Never add AI co-author trailers or attribution to git commits.

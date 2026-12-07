# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (Basalt `v0.7.1+` · GPTQ/RadixArk NVFP4 · DFlash2 / MTP)

Turnkey, local-first recipe to build and serve **`Qwen4-35B-A3B`** packed in Basalt's **one-copy `.basalt` format** (`dense_i8` + `hc_fp8` + `head_i8` + signed least-squares `IQ4_NL` PLE + embedded **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** + built-in **MTP `--spec 8`** + dynamic vision encoder in a single **32.0 GiB** pack) on a **single NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)**.

- **Decode (SparkDash native, `T=1.0`, thinking on, 512 tok)**:
  - **Prose**: **114.2 tok/s** C1 (70 ms TTFT warm) · **207.3** C4 *(peak 223.5)* · **296.0** C8 *(peak 316.3)*
  - **Code**: **173.8 tok/s** C1 (168 ms TTFT) · **275.9** C4 (80.7/str) · **353.1** C8 *(peak 379.8)* — **3.62× faster Code C1** than day-0 vLLM on the same Spark, and **+11% to +16% faster** than our `v0.7.0+` recipe.
- **Cold Prefill (SparkDash native, 0 cached tokens, `--prefill 32768 --ple-io ram`)**: **6,858.8 tok/s** @ 8K (1.23 s) · **6,826.9 tok/s** @ 16K (2.45 s) · **6,784.8 tok/s** @ 32K (4.89 s) · **6,572.6 tok/s** @ 64K (10.05 s) *(extended sweep: **6,331.7 tok/s** @ 128K · **5,797.0 tok/s** @ 229K, +426 tok/s over `v0.7.0+` at long context)*.
- **Fast Single-File Setup (`PACK_SOURCE=prebuilt`, default)**: Downloads **[`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)** (`32.0 GiB` GPTQ error-feedback calibrated NVFP4 from BF16 + signed least-squares `IQ4_NL` PLE + DFlash2 + MTP + vision) directly — no 47 GB multi-shard download or 15-minute Arm64 repack required. Optional `PACK_SOURCE=radixark` builds locally from `RadixArk/Qwen4-35B-A3B-NVFP4` (with `PLE_Q=iq4_nl` or `PLE_Q=q8_0`).
- **Memory & Features**: **19.6 GiB** loaded weights (`19.1 GiB` GPU + `0.5 GiB` RAM) + **10.7 GiB** GPU-driver hugepage-pinned `IQ4_NL` PLE table + **8 GiB** value-evicted RAM prefix cache + elastic `int8` KV pool (`48.3 GiB` max) + **`--vision dynamic`** (zero idle VRAM overhead), leaving **~58 GiB available RAM** on a single Spark.

<p align="center">
  <img src="docs/img/sparkdash-qwen4-basalt-boxes.jpg" alt="SparkDash native Decode (Prose & Code C1/C4/C8) and Cold Prefill (8K/16K/32K/64K) benchmarks for Qwen4-35B-A3B on 1x NVIDIA DGX Spark with Basalt v0.7.1+ (8935b540)" width="100%" />
</p>

## Install with Any AI Coding Agent (One Prompt)

Point Claude Code, Codex, `pi`, or Antigravity directly at this repo on your DGX Spark:

```text
Clone https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark and follow AGENTS.md to build Basalt v0.7.1+ for sm_121, download jesdga/Qwen4-35B-A3B-Basalt, start the server on 127.0.0.1:8000, and verify with a live smoke test.
```

Or run the two commands manually:

```bash
git clone https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark.git
cd Qwen4-35B-A3B-DGX-Spark
./build.sh      # builds Basalt v0.7.1+ (8935b540, sm_121), sets up venv, downloads 32.0 GiB prebuilt .basalt pack
./start.sh      # serves http://127.0.0.1:8000/v1 (DFlash2, int8 KV, 262K ctx, prefill=32768, ple-io=ram, 8 GiB value cache, vision=dynamic)
```

## What's New in Basalt `v0.7.1+` (`8935b540`) on DGX Spark GB10

DGX Spark's GB10 has **273 GB/s** unified memory bandwidth. Keeping dense projections and the 248K-vocabulary `lm_head` (~1.02 GB alone) in BF16 caps vLLM and SGLang around ~48 tok/s at concurrency 1.

**[Basalt `v0.7.1+` (`8935b540`)](https://github.com/jesdga95/basalt)** (`-DBASALT_MODELS=qwen4exp`, compiled natively for `sm_121`) brings major speed, quality, and correctness upgrades over `v0.7.0+` (`c4beef5`):

- **Faster solo DFlash 2 decode (`+11%` to `+14%`):** DFlash 2 drafter kernels and the INT8 output head top-k now launch as programmatic dependents (PDL) with fused elementwise tails, single-launch context K/V attention, and solo commit overlapping beside the output head (`173.8 tok/s` Code C1, `114.2 tok/s` Prose C1).
- **Faster multi-stream decode (`+13%` to `+16%`) with bitwise batch identity:** Wide `dense_sk` windows (>8 rows) run pipelined INT8 Tensor Core MMA tiles alongside a lean segmented GDN batch recurrence kernel (`275.9` Code C4, `353.1–379.8` Code C8, `296.0–316.3` Prose C8), while guaranteeing every slot produces bitwise-identical tokens alone and batched (`1–64` slots).
- **GPU-driver hugepage PLE RAM (`8935b540`):** `--ple-io ram` now collapses the 10.7 GiB `IQ4_NL` n-gram table into huge pages and pins it via GPU driver registration rather than `mlock` — eliminating `RLIMIT_MEMLOCK` failures/warnings under `systemd` and loading at **~11.9 GB/s**.
- **Higher-precision NVFP4 + signed least-squares `IQ4_NL` PLE:** Default `PACK_SOURCE=prebuilt` fetches **`jesdga/Qwen4-35B-A3B-Basalt`** (GPTQ error-feedback calibrated NVFP4 from BF16, KLD `0.0711` / Top-1 `93.67%` across 417 quality-suite conversations, AIME 2025 `29/30`, AIME 2026 `28/30`) with the upgraded signed least-squares `IQ4_NL` n-gram table. (`PACK_SOURCE=radixark` remains available to pack from `RadixArk/Qwen4-35B-A3B-NVFP4` locally, including `PLE_Q=q8_0`.)
- **Critical Blackwell GEMM/FP8 correctness fences (`e3c0779d`, `5236cb49`):** Shared-memory read-before-refill fences in the INT8 prompt GEMM and TMA FP8 kernels prevent bit corruption under concurrent copy traffic (~1% prefill tradeoff on 8K–16K vs `v0.7.0+`, while 128K–229K cold prefill is faster at `6,332` and `5,797 tok/s`).
- **Production server upgrades enabled by default:**
  - **Value-evicted prefix cache (`--conversation-cache-mib 8192 --conversation-cache-eviction value --prompt-cache-root 1024`):** Uses 8 GiB of idle Spark RAM to keep reused system prompts and parked conversations warm across turns, evicting by reuse value per MiB rather than age.
  - **Dynamic vision (`--vision dynamic`):** Verified live on `sm_121` — borrows expert-cache slots only while encoding images/video, holding zero VRAM at rest.
  - **API correctness:** Fixed Qwen4 `tool_choice: "required"` prefix (`7240c5f1`) and added `completion_tokens_details.reasoning_tokens` in `/v1/chat/completions` usage (`b9380cca`).

## Measured Speed Benchmarks (SparkDash Native Suite)

All primary measurements on **1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB LPDDR5X)**, `--kv int8`, `--max-context 262144`, official Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `thinking=on`), via **SparkDash** native Decode (512 tok/stream, C1 / C4 / C8) and Cold Prefill (8K / 16K / 32K / 64K, `0` cached tokens):

| Stack on 1× DGX Spark | Prose C1 | Prose C4 (agg / str) | Prose C8 (agg / str) | Code C1 | Code C4 (agg / str) | Code C8 (agg / str) | Prefill 8K | Prefill 16K | Prefill 32K | Prefill 64K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Basalt `v0.7.1+` (`8935b540`) + DFlash2 (`--prefill 32768 --ple-io ram`)** | **114.2 tok/s** | **207.3** *(56.6/s)* | **296.0** *(40.5/s)* | **173.8 tok/s** | **275.9** *(80.7/s)* | **353.1** *(56.5/s)* | **6,858.8 tok/s** *(1.23 s)* | **6,826.9 tok/s** *(2.45 s)* | **6,784.8 tok/s** *(4.89 s)* | **6,572.6 tok/s** *(10.05 s)* |
| Basalt `v0.7.0+` (`c4beef5`) + DFlash2 (historical) | 100.0 tok/s | 209.5 *(55.0/s)* | 288.2 *(38.1/s)* | 156.5 tok/s | 243.4 *(75.4/s)* | 328.5 *(52.7/s)* | 6,954.1 tok/s *(1.21 s)* | 6,955.0 tok/s *(2.39 s)* | 6,807.2 tok/s *(4.87 s)* | 6,631.5 tok/s *(9.96 s)* |
| Basalt `v0.6.2` + MTP (`--spec 8`, historical) | 97.8 tok/s | 151.4 *(40.1/s)* | — | 135.7 tok/s | 171.6 *(46.5/s)* | — | 3,965.4 tok/s *(2.11 s)* | 4,281.8 tok/s *(3.88 s)* | 4,353.9 tok/s *(7.59 s)* | — |
| Basalt `v0.6.2` + DFlash2 (historical) | 87.6 tok/s | 144.6 *(36.7/s)* | — | 113.5 tok/s | 142.6 *(37.8/s)* | — | *(same engine)* | *(same engine)* | *(same engine)* | — |
| vLLM day-0 (`vllm/vllm-openai:qwen4`, MTP=1) | 47.6 tok/s | 136.9 *(34.9/s)* | — | 48.0 tok/s | 143.7 *(37.1/s)* | — | 4,369.3 tok/s *(2.06 s)* | 4,095.4 tok/s *(4.19 s)* | 3,946.5 tok/s *(8.49 s)* | — |

*Notes:*
- Across repeated warm SparkDash runs on `v0.7.1+`, Prose reached up to `223.5` C4 / `316.3` C8 and Code reached up to `379.8` C8 (all raw runs recorded in [`results/sparkdash-basalt.json`](results/sparkdash-basalt.json)).
- Extended long-context cold prefill (`Basalt v0.7.1+`, `--prefill 32768 --ple-io ram`): **6,331.7 tok/s** @ 128K (19.21 s) · **5,797.0 tok/s** @ 229K (39.53 s) — see [`results/bench-v071.json`](results/bench-v071.json).

### Tuning Sweep Findings on 1× DGX Spark (`v0.7.1+`, [`results/bench-v071.json`](results/bench-v071.json))

| Variant Tested | Free RAM | Cold Prefill 8K–64K | Code `T=0` (`think=off`) C1 | Structured JSON `T=0` C1 / C2 agg | Takeaway |
|---|---:|---:|---:|---:|---|
| **`jesdga` prebuilt + `IQ4_NL` + `--prefill 32768` + DFlash2** *(default)* | **58 GiB** | **6,399–6,778** *(SparkDash 6,859)* | **165.5 tok/s** | **130.4 / 193.6 tok/s** | Best balance: 2× faster startup warmup (`7.2s`), max speed, single 32 GiB download |
| `jesdga` prebuilt + `IQ4_NL` + `--prefill 65536` + DFlash2 | 58 GiB | 6,436–6,812 *(SparkDash 6,835)* | 165.7 tok/s | 130.3 / 194.7 tok/s | Nearly identical prefill, 2× longer startup warmup (`14.8s`) & transient scratch (`8.4 GiB`) |
| `RadixArk` NVFP4 + signed `IQ4_NL` + `--prefill 32768` + DFlash2 | 58 GiB | 6,468–6,776 | 166.0 tok/s | 141.0 / 187.9 tok/s | Same speed class as prebuilt (`PACK_SOURCE=radixark`) |
| `RadixArk` NVFP4 + **`Q8_0` PLE** (20.3 GiB) + `--prefill 32768` + DFlash2 | 49 GiB | 6,504–6,756 | 161.1 tok/s | 113.3 / 171.3 tok/s | Optional 8-bit PLE (`PLE_Q=q8_0`); slightly slower decode due to 2× PLE memory traffic |
| `jesdga` prebuilt + `IQ4_NL` + `--prefill 32768` + **MTP (`--spec 8`)** | 59 GiB | 5,539–6,061 | 104.8 tok/s | 98.9 / 127.3 tok/s | DFlash2 beats MTP by +1,000 tok/s prefill & +35–58% structured/code decode |

Individual SparkDash box captures (Prose C1/C4/C8, Code C1/C4/C8, Cold Prefill 8K/16K/32K/64K):

| Prose Decode (`C1` / `C4` / `C8`) | Code Decode (`C1` / `C4` / `C8`) |
|---|---|
| ![SparkDash Prose Decode](docs/img/sparkdash-decode-prose.jpg) | ![SparkDash Code Decode](docs/img/sparkdash-decode-code.jpg) |

<p align="center">
  <img src="docs/img/sparkdash-prefill-8-16-32.jpg" alt="SparkDash Cold Prefill 8K, 16K, 32K, 64K for Qwen4-35B-A3B on Basalt v0.7.1+ (8935b540)" width="62%" />
</p>

Raw benchmark JSON: [`results/sparkdash-basalt.json`](results/sparkdash-basalt.json) (SparkDash native runs), [`results/bench-v071.json`](results/bench-v071.json) (`v0.7.1+` tuning sweep & 128K–229K cold prefill), and [`results/bench-v070.json`](results/bench-v070.json) (historical `v0.7.0+` sweep).

## Usage & Options

```bash
# Default build: Basalt v0.7.1+ (8935b540) + prebuilt jesdga/Qwen4-35B-A3B-Basalt (32.0 GiB)
./build.sh

# Optional local build from RadixArk/Qwen4-35B-A3B-NVFP4 (signed IQ4_NL or Q8_0 PLE)
PACK_SOURCE=radixark ./build.sh
PACK_SOURCE=radixark PLE_Q=q8_0 ./build.sh

# Default serve: DFlash2, int8 KV, 262K ctx, prefill=32768, ple-io=ram, 8 GiB value cache, vision=dynamic, loopback only
./start.sh

# Switch to built-in MTP drafter (--spec 8 + mapped draft vocab)
DRAFTER=mtp ./start.sh

# Stream PLE table from NVMe instead of pinning 10.7 GiB in RAM
PLE_IO=direct ./start.sh

# Disable dynamic vision or RAM prefix cache
VISION=off CONV_CACHE_MIB=0 ./start.sh

# Full 1M native context
CONTEXT=1048576 ./start.sh

# Cap per-turn thinking at 8,000 tokens
EXTRA_ARGS="--reasoning-budget-tokens 8000" ./start.sh

# Stop cleanly
./stop.sh
```

> **Security note**: `start.sh` binds to `127.0.0.1:8000` by default. Only pass `HOST=0.0.0.0` on a private/trusted network (or add `EXTRA_ARGS="--api-key YOUR_KEY"`).

### Low-Latency Structured Extraction & JSON Pipelines

For interactive extraction / transcription pipelines with repeated system prompts:
- Keep the default **`CONV_CACHE_MIB=8192` + `CONV_CACHE_EVICTION=value` + `PROMPT_CACHE_ROOT=1024`** so multi-thousand-token system prompts are reused across requests in ~0.3–0.6 s.
- Use **`temperature=0.0`** with either **`chat_template_kwargs: {"enable_thinking": false}`** (fastest: ~130–141 tok/s C1, ~194 tok/s C2 aggregate on structured JSON) or **`reasoning_effort: "low"`** (higher recall on subtle multi-field extractions while still benefiting from DFlash2 + prefix caching).
- Send independent extraction sub-tasks in parallel (C2–C4) to take advantage of Basalt `v0.7.1+`'s pipelined wide-window INT8 MMA continuous batching.

### Smoke Test (OpenAI-Compatible API)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-Basalt",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 256,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "reasoning_effort": "low"
  }'
```

### Wire Into `pi` (`~/.pi/agent/models.json`)

```json
{
  "providers": {
    "qwen4spark": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "dummy",
      "models": [
        {
          "id": "Qwen4-35B-A3B-Basalt",
          "name": "Qwen4-35B-A3B-Basalt",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 262144,
          "maxTokens": 32768,
          "compat": {
            "thinkingFormat": "openai",
            "supportsDeveloperRole": false,
            "supportsStore": false,
            "maxTokensField": "max_tokens"
          },
          "thinkingLevelMap": {
            "off": "none",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh"
          },
          "samplingParams": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20
          }
        }
      ]
    }
  }
}
```

## Tested vs. Untested Configurations

| Configuration | Status | Notes |
|---|---|---|
| 1× DGX Spark (`sm_121`), Basalt `v0.7.1+` (`8935b540`), `jesdga/Qwen4-35B-A3B-Basalt` (32.0 GiB), `--kv int8`, 262K ctx, `DRAFTER=dflash2`, `--prefill 32768`, `--ple-io ram`, `--conversation-cache-mib 8192 --conversation-cache-eviction value --prompt-cache-root 1024`, `--vision dynamic` | **Tested** | Primary SparkDash-benchmarked setup (`114.2` / `207.3` / `296.0` Prose; `173.8` / `275.9` / `353.1` Code; `6,859`–`6,573` cold prefill 8K–64K; `6,332` @ 128K; `5,797` @ 229K; live image vision, `tool_choice="required"`, `enable_thinking=false`, and `reasoning_tokens` usage verified) |
| Same `v0.7.1+` stack with `PACK_SOURCE=radixark` (`PLE_Q=iq4_nl` and `PLE_Q=q8_0`) | **Tested** | Verified in 5-config sweep (`results/bench-v071.json`) |
| Same `v0.7.1+` stack with `--prefill 65536` | **Tested** | SparkDash 8K–64K cold prefill verified (`6,835`–`6,592 tok/s`) |
| Same `v0.7.1+` stack with `DRAFTER=mtp --spec 8` | **Tested** | `5,539`–`6,061 tok/s` cold prefill, `104.8 tok/s` Code `T=0` |
| Full 1M context (`CONTEXT=1048576`) | **Untested here** | Supported upstream by Basalt; verified up to 229K cold prefill here |
| Video input (`--video-max-tokens`) | **Untested here** | FFmpeg 6 detected and enabled at startup; static image input verified live |

## Credits & Deepest Acknowledgements

> **Standing on the shoulders of giants.** This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report — **zero model weights and zero inference-engine source code are authored or hosted here.** Please read [`CREDITS.md`](CREDITS.md) for the complete acknowledgements, links, and upstream licenses.

- **[Jesús Gulfo (`jesdga95`) — Basalt](https://github.com/jesdga95/basalt)** ([basalt.jgulfo.com](https://basalt.jgulfo.com) · [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga)) — creator of the native `sm_121` CUDA inference engine (`v0.7.1+`, commit `8935b540`) and the prebuilt GPTQ-calibrated [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) pack (signed least-squares `IQ4_NL` PLE, GPU-driver hugepage RAM pinning, PDL DFlash2 drafter, wide-window pipelined INT8 MMA batching, value-evicted conversation cache, and OpenAI/Anthropic server frontend).
- **[NInfer (`Neroued/ninfer`)](https://github.com/Neroued/ninfer)** *(Apache 2.0)*, **[Infernix (`Wallawalla47/Infernix`)](https://github.com/Wallawalla47/Infernix)** *(Ian Ranson & contributors, Apache 2.0)*, **[ingine-batch (`satellitedown/ingine-batch`)](https://github.com/satellitedown/ingine-batch)** *(Apache 2.0)*, and **Basalt `v0.7.1` community contributors** — upstream Blackwell CUDA kernel designs and server enhancements credited inside Basalt's [`THIRD_PARTY_LICENSES`](https://github.com/jesdga95/basalt/blob/8935b540/THIRD_PARTY_LICENSES) and [`docs/changelog/0.7.1.md`](https://github.com/jesdga95/basalt/blob/8935b540/docs/changelog/0.7.1.md).
- **[Qwen Team (Alibaba Cloud)](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — creators of `Qwen/Qwen4-35B-A3B` (Apache 2.0), the hybrid GDN + QSA + PLE architecture, native 1M context, MTP layer, and official `encoding_qwen4.py` protocol.
- **[RadixArk](https://huggingface.co/RadixArk)** — creators of the DFlash 2 block drafter ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) and calibrated NVFP4 checkpoint ([`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)).
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [@MiaAI_lab](https://x.com/MiaAI_lab)) — creators of **SparkDash**, the DGX Spark monitoring & native Decode/Prefill benchmark suite used for every speed measurement and screenshot in this repository.
- **[vLLM](https://github.com/vllm-project/vllm)**, **[SGLang / LMSYS](https://github.com/sgl-project/sglang)**, **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**, **[ggml / `llama.cpp`](https://github.com/ggml-org/llama.cpp)**, **[NVIDIA CUDA / ModelOpt](https://developer.nvidia.com/cuda-toolkit)**, and **[Mario Zechner / `pi-mono`](https://github.com/badlogic/pi-mono)**.

## License

Wrapper scripts and documentation in this repository are MIT-licensed ([`LICENSE`](LICENSE)). Upstream models, drafters, and Basalt remain strictly under their respective upstream licenses. Not affiliated with or endorsed by any upstream organization.

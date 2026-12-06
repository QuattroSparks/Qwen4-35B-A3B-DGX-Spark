# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (Basalt `v0.7.0+` · RadixArk NVFP4 · DFlash2 / MTP)

Turnkey, local-first recipe to build and serve **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** packed in Basalt's **one-copy `v0.7.0` format** (`dense_i8` + `hc_fp8` + `head_i8` + `IQ4_NL` PLE + embedded **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** + built-in **MTP `--spec 8`** in a single **32.0 GiB** `.basalt` pack) on a **single NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)**.

- **Cold Prefill (SparkDash native, 0 cached tokens, `--prefill 32768 --ple-io ram`)**: **6,954.1 tok/s** @ 8K (1.21 s) · **6,955.0 tok/s** @ 16K (2.39 s) · **6,807.2 tok/s** @ 32K (4.87 s) · **6,631.5 tok/s** @ 64K (9.96 s) — **+56% to +75% faster** than our initial `v0.6.2` recipe *(extended sweep: **6,286 tok/s** @ 128K · **5,371 tok/s** @ 256K)*.
- **Decode (SparkDash native, `T=1.0`, thinking on, 512 tok)**:
  - **Prose**: **100.0 tok/s** C1 (250 ms TTFT) · **209.5** C4 (55.0/str) · **288.2** C8 (38.1/str)
  - **Code**: **156.5 tok/s** C1 (185 ms TTFT) · **243.4** C4 (75.4/str) · **328.5** C8 (52.7/str) — **3.26× faster Code C1** than day-0 vLLM on the same Spark.
- **Memory Footprint**: **19.6 GiB** loaded weights (`19.1 GiB` GPU + `0.5 GiB` RAM) + **10.7 GiB** RAM-pinned `IQ4_NL` PLE table + elastic `int8` KV pool (`48.3 GiB` max), leaving **~60 GiB available RAM** on a single Spark.

<p align="center">
  <img src="docs/img/sparkdash-qwen4-basalt-boxes.jpg" alt="SparkDash native Decode (Prose & Code C1/C4/C8) and Cold Prefill (8K/16K/32K/64K) benchmarks for Qwen4-35B-A3B on 1x NVIDIA DGX Spark with Basalt v0.7.0+ (c4beef5)" width="100%" />
</p>

## Install with Any AI Coding Agent (One Prompt)

Point Claude Code, Codex, `pi`, or Antigravity directly at this repo on your DGX Spark:

```text
Clone https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark and follow AGENTS.md to build Basalt for sm_121, download and pack RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2, start the server on 127.0.0.1:8000, and verify with a live smoke test.
```

Or run the two commands manually:

```bash
git clone https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark.git
cd Qwen4-35B-A3B-DGX-Spark
./build.sh      # builds Basalt v0.7.0+ (c4beef5, sm_121), sets up venv, downloads & packs (~32.0 GiB one-copy .basalt)
./start.sh      # serves http://127.0.0.1:8000/v1 (DFlash2, int8 KV, 262K ctx, --prefill 32768 --ple-io ram)
```

## Why Basalt `v0.7.0+` on DGX Spark GB10?

DGX Spark's GB10 has **273 GB/s** unified memory bandwidth. Keeping dense projections and the 248K-vocabulary `lm_head` (~1.02 GB alone) in BF16 caps vLLM and SGLang around ~48 tok/s at concurrency 1.

**[Basalt `v0.7.0+` (`c4beef5`)](https://github.com/jesdga95/basalt)** (`-DBASALT_MODELS=qwen4exp`, compiled natively for `sm_121`):
- Keeps **RadixArk's calibrated NVFP4 routed experts verbatim** (near-BF16 accuracy: KLD **0.0196**, median **0.0027**, Top-1 **95.69%**, PPL ratio **1.0009** vs BF16; AIME 2025 **88.33% vs 88.33% BF16**).
- Packs **INT8 dense projections (`dense_i8`)**, **FP8 hyper-connections (`hc_fp8`)**, and an **INT8 248K `lm_head` (`head_i8`)** — unlocking NInfer-ported INT8 Tensor Core prompt GEMMs, TMA NVFP4 MoE prefill, chunked 16-token Tensor-Core GDN prefill, and block-union QSA sparse attention.
- Compresses the n-gram PLE table to **`IQ4_NL` (10.7 GiB)** and pins it in unified RAM (`--ple-io ram`), eliminating NVMe I/O stalls on cold prefill while still leaving **~60 GiB RAM free**.
- Allocates **dedicated prompt scratch buffers** (`--prefill 32768`, avoiding the default `2048` clamp when no expert profile is passed) with zero expert slot borrowing or DMA refills.
- Uses **zero-doorbell CUDA graphs** and packs **both lossless speculative drafters in one `.basalt` file**:
  - **`DRAFTER=dflash2`** *(default, embedded `RadixArk/Qwen4-35B-A3B-Dflash2`)*: fastest overall on `v0.7.0+` — avoids prefilling an extra MTP layer over long prompts (**+800–900 tok/s** faster cold prefill) while delivering **100.0 / 209.5 / 288.2 tok/s** Prose and **156.5 / 243.4 / 328.5 tok/s** Code at C1 / C4 / C8.
  - **`DRAFTER=mtp`** *(1-env-var toggle, `--spec 8` + mapped `qwen4-mtp.txt` draft vocab)*: bitwise-exact greedy alternative.
- Renders conversations with Qwen's native **`encoding_qwen4.py`** protocol (clean tool schemas, tool-result roles, and `reasoning_effort` levels `none`/`low`/`high`/`xhigh`).

## Measured Speed Benchmarks (SparkDash Native Suite)

All primary measurements on **1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB LPDDR5X)**, `--kv int8`, `--max-context 262144`, official Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `thinking=on`), via **SparkDash** native Decode (512 tok/stream, C1 / C4 / C8) and Cold Prefill (8K / 16K / 32K / 64K, `0` cached tokens):

| Stack on 1× DGX Spark | Prose C1 | Prose C4 (agg / str) | Prose C8 (agg / str) | Code C1 | Code C4 (agg / str) | Code C8 (agg / str) | Prefill 8K | Prefill 16K | Prefill 32K | Prefill 64K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Basalt `v0.7.0+` (`c4beef5`) + DFlash2 (`--prefill 32768 --ple-io ram`)** | **100.0 tok/s** | **209.5** *(55.0/s)* | **288.2** *(38.1/s)* | **156.5 tok/s** | **243.4** *(75.4/s)* | **328.5** *(52.7/s)* | **6,954.1 tok/s** *(1.21 s)* | **6,955.0 tok/s** *(2.39 s)* | **6,807.2 tok/s** *(4.87 s)* | **6,631.5 tok/s** *(9.96 s)* |
| Basalt `v0.6.2` + MTP (`--spec 8`, historical) | 97.8 tok/s | 151.4 *(40.1/s)* | — | 135.7 tok/s | 171.6 *(46.5/s)* | — | 3,965.4 tok/s *(2.11 s)* | 4,281.8 tok/s *(3.88 s)* | 4,353.9 tok/s *(7.59 s)* | — |
| Basalt `v0.6.2` + DFlash2 (historical) | 87.6 tok/s | 144.6 *(36.7/s)* | — | 113.5 tok/s | 142.6 *(37.8/s)* | — | *(same engine)* | *(same engine)* | *(same engine)* | — |
| vLLM day-0 (`vllm/vllm-openai:qwen4`, MTP=1) | 47.6 tok/s | 136.9 *(34.9/s)* | — | 48.0 tok/s | 143.7 *(37.1/s)* | — | 4,369.3 tok/s *(2.06 s)* | 4,095.4 tok/s *(4.19 s)* | 3,946.5 tok/s *(8.49 s)* | — |

Extended long-context cold prefill sweep (`Basalt v0.7.0+` `c4beef5`, DFlash2, `--ple-io ram`): **6,286 tok/s** @ 128K (20.85 s) · **5,371 tok/s** @ 256K (46.45 s) — see [`results/bench-v070.json`](results/bench-v070.json).

Individual SparkDash box captures (Prose C1/C4/C8, Code C1/C4/C8, Cold Prefill 8K/16K/32K/64K):

| Prose Decode (`C1` / `C4` / `C8`) | Code Decode (`C1` / `C4` / `C8`) |
|---|---|
| ![SparkDash Prose Decode](docs/img/sparkdash-decode-prose.jpg) | ![SparkDash Code Decode](docs/img/sparkdash-decode-code.jpg) |

<p align="center">
  <img src="docs/img/sparkdash-prefill-8-16-32.jpg" alt="SparkDash Cold Prefill 8K, 16K, 32K, 64K for Qwen4-35B-A3B on Basalt v0.7.0+ (c4beef5)" width="62%" />
</p>

Raw benchmark JSON: [`results/sparkdash-basalt.json`](results/sparkdash-basalt.json) (SparkDash native runs) and [`results/bench-v070.json`](results/bench-v070.json) (chunk-size / PLE / 128K–256K sweep).

## Usage & Options

```bash
# Default: DFlash2, int8 KV, 262K context, --prefill 32768, --ple-io ram, loopback only
./start.sh

# Switch to built-in MTP drafter (--spec 8 + mapped draft vocab)
DRAFTER=mtp ./start.sh

# Stream PLE table from NVMe instead of pinning 10.7 GiB in RAM
PLE_IO=direct ./start.sh

# Full 1M native context
CONTEXT=1048576 ./start.sh

# Cap per-turn thinking at 8,000 tokens
EXTRA_ARGS="--reasoning-budget-tokens 8000" ./start.sh

# Stop cleanly
./stop.sh
```

> **Security note**: `start.sh` binds to `127.0.0.1:8000` by default. Only pass `HOST=0.0.0.0` on a private/trusted network (or add `EXTRA_ARGS="--api-key YOUR_KEY"`).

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
          "input": ["text"],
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
| 1× DGX Spark (`sm_121`), Basalt `v0.7.0+` (`c4beef5`), one-copy `dense_i8`/`hc_fp8`/`head_i8`/`IQ4_NL` pack, `--kv int8`, 262K ctx, `DRAFTER=dflash2`, `--prefill 32768 --ple-io ram` | **Tested** | Primary SparkDash-benchmarked setup (`6,954` / `6,955` / `6,807` / `6,632` cold prefill 8K–64K; `100.0` / `209.5` / `288.2` Prose and `156.5` / `243.4` / `328.5` Code at C1/C4/C8) |
| Same `v0.7.0+` stack with `DRAFTER=mtp --spec 8` | **Tested** | `5,694`–`5,944` cold prefill (`--prefill 16384 --ple-io ram`) |
| 1× DGX Spark (`sm_121`), Basalt `v0.6.2` (`8d6b695`), `--kv int8`, 262K ctx | **Tested** | Historical baseline (`results/sparkdash-basalt.json`) |
| Full 1M context (`CONTEXT=1048576`) | **Untested here** | Supported upstream by Basalt; verified up to 256K cold prefill here |
| Vision/video (`--vision dynamic`) | **Untested here** | Vision `mmproj` is packed by `build.sh`; add `EXTRA_ARGS="--vision dynamic"` |

## Credits & Deepest Acknowledgements

> **Standing on the shoulders of giants.** This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report — **zero model weights and zero inference-engine source code are authored or hosted here.** Please read [`CREDITS.md`](CREDITS.md) for the complete acknowledgements, links, and upstream licenses.

- **[Jesús Gulfo (`jesdga95`) — Basalt](https://github.com/jesdga95/basalt)** ([basalt.jgulfo.com](https://basalt.jgulfo.com) · [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga)) — creator of the entire native `sm_121` CUDA inference engine (`v0.7.0+`, commit `c4beef5`), one-copy `dense_i8`/`hc_fp8`/`head_i8`/`IQ4_NL` converter, dedicated prompt buffers, continuous batcher, zero-doorbell CUDA graphs, elastic `int8` KV pool, verbatim RadixArk NVFP4 expert execution, embedded DFlash2 & pruned MTP drafters, and OpenAI/Anthropic server frontend.
- **[NInfer (`Neroued/ninfer`)](https://github.com/Neroued/ninfer)** *(Apache 2.0)*, **[Infernix (`Wallawalla47/Infernix`)](https://github.com/Wallawalla47/Infernix)** *(Ian Ranson & contributors, Apache 2.0)*, **[ingine-batch (`satellitedown/ingine-batch`)](https://github.com/satellitedown/ingine-batch)** *(Apache 2.0)*, and **`xyehya` & Basalt community contributors** — upstream Blackwell CUDA kernel designs (INT8 W8A8 prompt GEMMs, NVFP4 TMA MoE, fused hyper-connections, chunked GDN recurrence, block-union QSA attention/indexer, and DFlash2 top-k head/Q8 projections) adapted and credited inside Basalt's [`THIRD_PARTY_LICENSES`](https://github.com/jesdga95/basalt/blob/c4beef5/THIRD_PARTY_LICENSES).
- **[Qwen Team (Alibaba Cloud)](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — creators of `Qwen/Qwen4-35B-A3B` (Apache 2.0), the hybrid GDN + QSA + PLE architecture, native 1M context, MTP layer, and official `encoding_qwen4.py` protocol.
- **[RadixArk](https://huggingface.co/RadixArk)** — creators of the calibrated NVFP4 checkpoint ([`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)) and DFlash 2 block drafter ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)).
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [@MiaAI_lab](https://x.com/MiaAI_lab)) — creators of **SparkDash**, the DGX Spark monitoring & native Decode/Prefill benchmark suite used for every speed measurement and screenshot in this repository.
- **[vLLM](https://github.com/vllm-project/vllm)**, **[SGLang / LMSYS](https://github.com/sgl-project/sglang)**, **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**, **[ggml / `llama.cpp`](https://github.com/ggml-org/llama.cpp)**, **[NVIDIA CUDA / ModelOpt](https://developer.nvidia.com/cuda-toolkit)**, and **[Mario Zechner / `pi-mono`](https://github.com/badlogic/pi-mono)**.

## License

Wrapper scripts and documentation in this repository are MIT-licensed ([`LICENSE`](LICENSE)). Upstream models, drafters, and Basalt remain strictly under their respective upstream licenses. Not affiliated with or endorsed by any upstream organization.

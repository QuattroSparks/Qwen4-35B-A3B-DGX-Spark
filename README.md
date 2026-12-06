# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (Basalt `v0.6.2` · RadixArk NVFP4 · MTP / DFlash2)

Turnkey, local-first recipe to build and serve **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (with both built-in **MTP `--spec 8`** + pruned draft vocab and embedded **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** in one `.basalt` pack) on a **single NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)**.

- **Decode (SparkDash, `T=1.0`, thinking on)**: **97.8 tok/s** Prose C1 (**151.4** C4) · **135.7 tok/s** Code C1 (**171.6** C4) — **2.05–2.83× faster C1** than day-0 vLLM on the same Spark.
- **Cold Prefill (SparkDash, 3 samples each)**: **3,965 tok/s** @ 8K (2.11 s) · **4,282 tok/s** @ 16K (3.88 s) · **4,354 tok/s** @ 32K (7.59 s).
- **220K Live Context**: **101.8 tok/s** decode at 219,846 tokens with **1.2 s** TTFT on a 216.6K prompt cache hit.
- **Memory Footprint**: **19.7 GiB** total loaded (`19.2 GiB` GPU + `0.5 GiB` RAM), leaving **~74 GiB free** on a single Spark.

<p align="center">
  <img src="docs/img/sparkdash-qwen4-basalt-boxes.jpg" alt="SparkDash native Decode (Prose & Code C1/C4) and Cold Prefill (8K/16K/32K) benchmarks for Qwen4-35B-A3B on 1x NVIDIA DGX Spark with Basalt v0.6.2" width="100%" />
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
./build.sh      # builds Basalt v0.6.2 (sm_121), sets up venv, downloads & packs (~44 GB .basalt)
./start.sh      # serves http://127.0.0.1:8000/v1 (MTP --spec 8, int8 KV, 262K ctx)
```

## Why Basalt on DGX Spark GB10?

DGX Spark's GB10 has **273 GB/s** unified memory bandwidth. Keeping dense projections and the 248K-vocabulary `lm_head` (~1.02 GB alone) in BF16 caps vLLM and SGLang around ~48 tok/s at concurrency 1.

**[Basalt `v0.6.2`](https://github.com/jesdga95/basalt)** (`-DBASALT_MODELS=qwen4exp`, compiled natively for `sm_121`):
- Keeps **RadixArk's calibrated NVFP4 routed experts verbatim** (near-BF16 accuracy: KLD **0.0196**, median **0.0027**, Top-1 **95.69%**, PPL ratio **1.0009** vs BF16; AIME 2025 **88.33% vs 88.33% BF16**).
- Quantizes dense projections and the 248K `lm_head` to **Q6_K / Q8_0**, streams the Q8_0 per-layer n-gram embedding (PLE) table cleanly, and keeps **100% of routed experts resident** with an elastic **`int8` KV pool** (4.19M cells across 16 slots, 262K default / 1M native context).
- Uses **zero-doorbell CUDA graphs** and packs **both lossless speculative drafters in one `.basalt` file**:
  - **`DRAFTER=mtp`** *(default, `--spec 8` + 2-tier pruned `qwen4-mtp.txt` draft vocab)*: **fastest on GB10** for prose, code, and reasoning (`97.8` prose / `135.7` code C1; `151.4` / `171.6` C4), bitwise-exact greedy.
  - **`DRAFTER=dflash2`** *(embedded `RadixArk/Qwen4-35B-A3B-Dflash2`, 1-env-var toggle)*: excels on rigid JSON / structured schemas.
- Renders conversations with Qwen's native **`encoding_qwen4.py`** protocol (clean tool schemas, tool-result roles, and `reasoning_effort` levels `none`/`low`/`high`/`xhigh`).

## Measured Speed Benchmarks (SparkDash Native Suite)

All measurements on **1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB LPDDR5X)**, `--kv int8`, `--max-context 262144`, official Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `thinking=on`), via SparkDash native Decode (512 tok/stream, C1 & C4) and Cold Prefill (8K / 16K / 32K, 3 samples each, `0` cached tokens):

| Stack on 1× DGX Spark | Prose C1 | Prose C4 (agg / stream) | Code C1 | Code C4 (agg / stream) | Prefill 8K | Prefill 16K | Prefill 32K |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Basalt `v0.6.2` + MTP (`--spec 8`)** | **97.8 tok/s** | **151.4** (40.1/s) | **135.7 tok/s** | **171.6** (46.5/s) | 3,965 tok/s (2.11 s) | **4,282 tok/s** (3.88 s) | **4,354 tok/s** (7.59 s) |
| **Basalt `v0.6.2` + DFlash2** | 87.6 tok/s | 144.6 (36.7/s) | 113.5 tok/s | 142.6 (37.8/s) | *(same engine)* | *(same engine)* | *(same engine)* |
| vLLM day-0 (`vllm/vllm-openai:qwen4`, MTP=1) | 47.6 tok/s | 136.9 (34.9/s) | 48.0 tok/s | 143.7 (37.1/s) | **4,369 tok/s** (2.06 s) | 4,095 tok/s (4.19 s) | 3,947 tok/s (8.49 s) |

Individual SparkDash box captures (Prose C1/C4, Code C1/C4, Cold Prefill 8K/16K/32K):

| Prose Decode (`C1` / `C4`) | Code Decode (`C1` / `C4`) |
|---|---|
| ![SparkDash Prose Decode](docs/img/sparkdash-decode-prose.jpg) | ![SparkDash Code Decode](docs/img/sparkdash-decode-code.jpg) |

<p align="center">
  <img src="docs/img/sparkdash-prefill-8-16-32.jpg" alt="SparkDash Cold Prefill 8K, 16K, 32K for Qwen4-35B-A3B on Basalt v0.6.2" width="62%" />
</p>

Raw benchmark JSON: [`results/sparkdash-basalt.json`](results/sparkdash-basalt.json).

## Usage & Options

```bash
# Default: MTP (--spec 8 + draft vocab), int8 KV, 262K context, loopback only
./start.sh

# Switch to embedded DFlash2 block drafter (e.g., for heavy JSON/structured output)
DRAFTER=dflash2 ./start.sh

# Full 1M native context
CONTEXT=1048576 ./start.sh

# Cap per-turn thinking at 8,000 tokens
EXTRA_ARGS="--reasoning-budget-tokens 8000" ./start.sh

# Stop cleanly
./stop.sh
```

> **Security note**: `start.sh` binds to `127.0.0.1:8000` by default. Only pass `HOST=0.0.0.0` on a private/trusted network (or add `EXTRA_ARGS="--api-key YOUR_KEY"`).

### Optional: Looped Reasoning (`Looped-Qwen4-35B-A3B`, Untested on Spark)

- **Basalt status:** Native `--loop-adapter` support for [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT, Jason Titus — loops layers `L12..27` for `T=2` or `T=3` passes over untouched base weights with zero layer LoRAs; upstream H100 FP8 paired scorecard reports `+18.33 pp` on LiveCodeBench v6, `+12.12 pp` on LCB Hard, `+6.67 pp` on AIME 2024, and `+3.33 pp` on BFCL at `T=3`) is **not yet implemented in Basalt** (tracked upstream in [`jesdga95/basalt#1512`](https://github.com/jesdga95/basalt/issues/1512)).
- **vLLM plugin path (`start-vllm-looped.sh` — untested here):** If you want recurrent-depth `T=2`/`T=3` (plus optional `LoopCD`) on DGX Spark today, [`start-vllm-looped.sh`](start-vllm-looped.sh) wraps `vllm/vllm-openai:qwen4` with Jason Titus's zero-fork [`vllm_looped_qwen38`](https://github.com/jasontitus/loopedqwen) plugin and `ckpt_best_alesha_v3.safetensors` over `Qwen/Qwen4-35B-A3B-FP8`:

```bash
# Optional experimental vLLM looped server (untested on DGX Spark GB10 here)
./start-vllm-looped.sh                  # T=3 pure recurrence on http://127.0.0.1:8000/v1
LOOP_PASSES=2 ./start-vllm-looped.sh    # T=2 faster compromise
LOOP_CD_OMEGA=0.15 ./start-vllm-looped.sh  # T=3 + LoopCD-Hidden
docker rm -f qwen4-vllm-looped          # stop container
```

> Expect lower single-stream decode speed than Basalt (`~1.8×` more layer applications at `T=3`, plus vLLM's BF16 dense/head bandwidth overhead on GB10), in exchange for the recurrent-depth reasoning lift.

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
| 1× DGX Spark (`sm_121`), Basalt `v0.6.2` (`8d6b695`), `--kv int8`, 262K ctx, `DRAFTER=mtp` | **Tested** | Primary benchmarked setup (`97.8`/`135.7` C1, `151.4`/`171.6` C4, `3,965`–`4,354` cold prefill) |
| Same stack with `DRAFTER=dflash2` (embedded `RadixArk/Qwen4-35B-A3B-Dflash2`) | **Tested** | Benchmarked in SparkDash (`87.6`/`113.5` C1, `144.6`/`142.6` C4) |
| Full 1M context (`CONTEXT=1048576`) | **Untested here** | Supported upstream by Basalt; verified up to 220K live context in 262K mode |
| Vision/video (`--vision dynamic`) | **Untested here** | Vision `mmproj` is packed by `build.sh`; add `EXTRA_ARGS="--vision dynamic"` |
| `--ple-io ram` (pin Q8_0 PLE in RAM) | **Untested here** | Default NVMe direct I/O already delivers 3,965–4,354 tok/s prefill |
| `start-vllm-looped.sh` (`Looped-Qwen4-35B-A3B` via `vllm/vllm-openai:qwen4` + `vllm_looped_qwen38`) | **Untested here** | Optional recurrent-depth `T=2`/`T=3` (+ `LoopCD`) launcher; not deployed or benchmarked on DGX Spark here. Basalt native loop support is tracked in [`jesdga95/basalt#1512`](https://github.com/jesdga95/basalt/issues/1512). |

## Credits & Deepest Acknowledgements

> **Standing on the shoulders of giants.** This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report — **zero model weights and zero inference-engine source code are authored or hosted here.** Please read [`CREDITS.md`](CREDITS.md) for the complete acknowledgements, links, and upstream licenses.

- **[Jesús Gulfo (`jesdga95`) — Basalt](https://github.com/jesdga95/basalt)** ([basalt.jgulfo.com](https://basalt.jgulfo.com) · [GitHub Sponsors](https://github.com/sponsors/jesdga95)) — creator of the entire native `sm_121` CUDA inference engine (`v0.6.2`, commit `8d6b695`), converter, zero-doorbell CUDA graphs, elastic `int8` KV pool, verbatim RadixArk NVFP4 expert execution, pruned MTP draft vocabulary, embedded DFlash2 drafter support, and OpenAI/Anthropic server frontend.
- **[Qwen Team (Alibaba Cloud)](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — creators of `Qwen/Qwen4-35B-A3B` (Apache 2.0), the hybrid GDN + QSA + PLE architecture, native 1M context, MTP layer, and official `encoding_qwen4.py` protocol.
- **[RadixArk](https://huggingface.co/RadixArk)** — creators of the calibrated NVFP4 checkpoint ([`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)) and DFlash 2 block drafter ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)).
- **[Jason Titus (`@sliderforthewin` / `jasontitus`)](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)** — creator of [`Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT), the open-channel pure-recurrence adapter (`ckpt_best_alesha_v3.safetensors`) and zero-fork [`vllm_looped_qwen38`](https://github.com/jasontitus/loopedqwen) CUDA plugin ([`loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next)).
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [@MiaAI_lab](https://x.com/MiaAI_lab)) — creators of **SparkDash**, the DGX Spark monitoring & native Decode/Prefill benchmark suite used for every speed measurement and screenshot in this repository.
- **[vLLM](https://github.com/vllm-project/vllm)**, **[SGLang / LMSYS](https://github.com/sgl-project/sglang)**, **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**, **[ggml / `llama.cpp`](https://github.com/ggml-org/llama.cpp)**, **[NVIDIA CUDA / ModelOpt](https://developer.nvidia.com/cuda-toolkit)**, and **[Mario Zechner / `pi-mono`](https://github.com/badlogic/pi-mono)**.

## License

Wrapper scripts and documentation in this repository are MIT-licensed ([`LICENSE`](LICENSE)). Upstream models, drafters, and Basalt remain strictly under their respective upstream licenses. Not affiliated with or endorsed by any upstream organization.

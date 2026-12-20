# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (Basalt `v0.10.0` · GPTQ NVFP4 / MXFP8 · DFlash2 / MTP)

Turnkey, local-first recipe to install and serve **`Qwen4-35B-A3B`** in Basalt's **one-copy `.basalt` format** (`dense_i8` + `hc_fp8` + `head_i8` + signed least-squares `IQ4_NL` PLE + embedded **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** + built-in **MTP `--spec 8`** + dynamic vision encoder in a single **32.0 GiB** NVFP4 pack, or optional **57.6 GiB** MXFP8 8-bit pack) on a **single NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory)**.

- **Decode (SparkDash native, Basalt `v0.10.0`, `--kv int8`, `T=1.0`, thinking on, 512 tok)**:
  - **Prose**: **120.5 tok/s** C1 (62 ms TTFT) · **268.0** C4 *(72.1/str)* · **383.8** C8 *(49.9/str)* — **+29% faster C4 & C8** than `v0.7.1+`.
  - **Code**: **219.7 tok/s** C1 (167 ms TTFT) · **344.2** C4 *(104.6/str)* · **427.8** C8 *(64.1/str)* — **4.58× faster Code C1** than day-0 vLLM on the same Spark, and **+26% faster Code C1** than `v0.7.1+`.
- **Cold Prefill (SparkDash native, 0 cached tokens, `--prefill 32768 --ple-io ram`)**:
  - **`--kv int8` (default)**: **7,378.5 tok/s** @ 8K *(peak 7,465, 1.18 s)* · **7,092.4** @ 16K *(2.39 s)* · **6,995.3** @ 32K *(4.80 s)* · **6,717.4** @ 64K *(9.86 s)*.
  - **`--kv nvfp4` (fast prefill / 2× smaller KV)**: **7,722.2 tok/s** @ 8K *(1.13 s)* · **7,746.7** @ 16K *(2.19 s)* · **7,606.2** @ 32K *(4.39 s)* · **7,484.2** @ 64K *(peak 7,596, 8.87 s — +767 tok/s over `int8` at 64K)*.
- **5-Second Engine Setup (`INSTALL_METHOD=release`, default)**: Downloads the official SHA-256-verified **`basalt-v0.10.0-linux-arm64.tar.gz`** archive (static CUDA runtime, `sm_121`), syncs its locked Python environment with `uv sync --locked`, runs `basalt doctor`, and fetches **[`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)** (`Qwen4-35B-A3B-NVFP4.basalt`, 32.0 GiB, or optional `PACK_QUANT=mxfp8` 57.6 GiB). No CUDA compilation required unless using `INSTALL_METHOD=source`.
- **Memory & Features**: **47.2 GiB** loaded in **13.8 s** (`19.1 GiB` CUDA0 + `17.4 GiB` RAM + `10.7 GiB` GPU-driver hugepage-pinned `IQ4_NL` PLE) + **8 GiB** page-locked value-evicted RAM prefix cache + elastic KV pool (`47.3 GiB` max `int8` / `28.6 GiB` max `nvfp4`, ceiling 4.19M tokens across 16 slots) + **`--vision dynamic --media-cache`**, leaving **58–59 GiB available RAM** on a single Spark.

## Install with Any AI Coding Agent (One Prompt)

Point Claude Code, Codex, `pi`, or Antigravity directly at this repo on your DGX Spark:

```text
Clone https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark and follow AGENTS.md to install Basalt v0.10.0 for sm_121, download jesdga/Qwen4-35B-A3B-Basalt, start the server on 127.0.0.1:8000, and verify with a live smoke test.
```

Or run the two commands manually:

```bash
git clone https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark.git
cd Qwen4-35B-A3B-DGX-Spark
./build.sh      # installs official Basalt v0.10.0 Arm64 release + uv sync --locked + basalt doctor + 32.0 GiB NVFP4 pack
./start.sh      # serves http://127.0.0.1:8000/v1 (DFlash2, int8 KV, 262K ctx, prefill=32768, ple-io=ram, 8 GiB cache, vision=dynamic + media-cache)
```

## What's New in Basalt `v0.10.0` (`a4cfc94f`) on DGX Spark GB10

DGX Spark's GB10 has **273 GB/s** unified memory bandwidth. Keeping dense projections and the 248K-vocabulary `lm_head` (~1.02 GB alone) in BF16 caps vLLM and SGLang around ~48 tok/s at concurrency 1.

Upgrading from `v0.7.1+` (`8935b540`) to **[Basalt `v0.10.0` (`a4cfc94f`)](https://github.com/jesdga95/basalt)** delivers major DGX Spark (`sm_121`) speedups and operational improvements:

- **+26% solo Code decode & +29% multi-stream Prose decode (`v0.7.2`–`v0.10.0`):** Narrow NVFP4 decode tiles tuned for compact integrated GPUs (`SM <= 64`, GB10) with persistent bulk copies, 6-bit screened bit-plane `head_i8`, sliced Q8 MMA staging, batched DFlash 2 CUDA graph capture, PDL-chained combine with `gdn_commit_lazy` forking, wide-window `hc_fp8` / `x2048` kernels, and solo DFlash 2 PLE anchor prefetch lift Code C1 from `173.8 → 219.7 tok/s`, Code C4 from `275.9 → 344.2`, Code C8 from `353.1 → 427.8`, and Prose C8 from `296.0 → 383.8 tok/s`.
- **Faster cold prefill + direct-decode `--kv nvfp4` (`7,484–7,747 tok/s`):** PDL-launched split-D attention and `gr_up_mix_q` improvements boost `--kv int8` cold prefill to `7,378.5 tok/s` @ 8K (`+520 tok/s` vs `v0.7.1+`). Switching to `KV=nvfp4 ./start.sh` activates direct-decode split-D NVFP4 attention and fused BF16 K/V append, pushing cold prefill to **7,746.7 tok/s @ 16K** and **7,484.2 tok/s @ 64K** (`+912 tok/s` over `v0.7.1+`) while shrinking the max elastic KV pool from `47.3 → 28.6 GiB`.
- **Official Arm64 release tarball + `uv` + `basalt doctor`:** Default `INSTALL_METHOD=release` installs the signed/SHA-256-verified `basalt-v0.10.0-linux-arm64.tar.gz` binary and syncs its locked Python environment (`uv sync --locked`) in seconds.
- **Official 8-bit `Qwen4-35B-A3B-MXFP8.basalt` pack (`57.6 GiB`):** Available via `PACK_QUANT=mxfp8 ./build.sh` (MXFP8 routed experts + `Q8_0` dense projections + `Q8_0` PLE; upstream quality suite v2 KLD `0.0390` / Top-1 `95.37%` vs NVFP4 `0.0711` / `93.67%`).
- **Production server & long-agent upgrades:**
  - **Page-locked parked conversations:** `--conversation-cache-mib 8192` now page-locks parked K/V in RAM to avoid Linux kernel reclaim page-fault stalls on conversation switches.
  - **Respelled long-agent resume past 131K:** Streaming prefix matching resumes retokenized conversations at any length instead of falling back to root past 131K, and preserves post-tool-call turn checkpoints on-slot.
  - **Dynamic vision + `--media-cache`:** Enabled by default (`VISION=dynamic MEDIA_CACHE=1`); adjacent images without text between them are handled cleanly (`v0.10.0`), and `/v1/responses` streams reasoning once on the requested channel.

## Measured Speed Benchmarks (SparkDash Native Suite)

All measurements on **1× NVIDIA DGX Spark (GB10 `sm_121`, 128 GB LPDDR5X)**, `--max-context 262144`, official Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `thinking=on`), via **SparkDash** native Decode (512 tok/stream, C1 / C4 / C8) and Cold Prefill (8K / 16K / 32K / 64K, `0` cached tokens):

| Stack on 1× DGX Spark | Prose C1 | Prose C4 (agg / str) | Prose C8 (agg / str) | Code C1 | Code C4 (agg / str) | Code C8 (agg / str) | Prefill 8K | Prefill 16K | Prefill 32K | Prefill 64K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Basalt `v0.10.0` (`a4cfc94f`) + DFlash2 (`--kv int8`, default)** | **120.5 tok/s** | **268.0** *(72.1/s)* | **383.8** *(49.9/s)* | **219.7 tok/s** | **344.2** *(104.6/s)* | **427.8** *(64.1/s)* | **7,378.5 tok/s** *(1.18 s)* | **7,092.4 tok/s** *(2.39 s)* | **6,995.3 tok/s** *(4.80 s)* | **6,717.4 tok/s** *(9.86 s)* |
| **Basalt `v0.10.0` (`a4cfc94f`) + DFlash2 (`--kv nvfp4`)** | **121.3 tok/s** | **267.6** *(70.8/s)* | **359.5** *(50.2/s)* | **210.7 tok/s** | **329.4** *(97.8/s)* | **432.1** *(63.2/s)* | **7,722.2 tok/s** *(1.13 s)* | **7,746.7 tok/s** *(2.19 s)* | **7,606.2 tok/s** *(4.39 s)* | **7,484.2 tok/s** *(8.87 s)* |
| Basalt `v0.7.1+` (`8935b540`) + DFlash2 (`--kv int8`, historical) | 114.2 tok/s | 207.3 *(56.6/s)* | 296.0 *(40.5/s)* | 173.8 tok/s | 275.9 *(80.7/s)* | 353.1 *(56.5/s)* | 6,858.8 tok/s *(1.23 s)* | 6,826.9 tok/s *(2.45 s)* | 6,784.8 tok/s *(4.89 s)* | 6,572.6 tok/s *(10.05 s)* |
| Basalt `v0.7.0+` (`c4beef5`) + DFlash2 (historical) | 100.0 tok/s | 209.5 *(55.0/s)* | 288.2 *(38.1/s)* | 156.5 tok/s | 243.4 *(75.4/s)* | 328.5 *(52.7/s)* | 6,954.1 tok/s *(1.21 s)* | 6,955.0 tok/s *(2.39 s)* | 6,807.2 tok/s *(4.87 s)* | 6,631.5 tok/s *(9.96 s)* |
| Basalt `v0.6.2` + MTP (`--spec 8`, historical) | 97.8 tok/s | 151.4 *(40.1/s)* | — | 135.7 tok/s | 171.6 *(46.5/s)* | — | 3,965.4 tok/s *(2.11 s)* | 4,281.8 tok/s *(3.88 s)* | 4,353.9 tok/s *(7.59 s)* | — |
| vLLM day-0 (`vllm/vllm-openai:qwen4`, MTP=1) | 47.6 tok/s | 136.9 *(34.9/s)* | — | 48.0 tok/s | 143.7 *(37.1/s)* | — | 4,369.3 tok/s *(2.06 s)* | 4,095.4 tok/s *(4.19 s)* | 3,946.5 tok/s *(8.49 s)* | — |

Raw benchmark JSON: [`results/sparkdash-basalt.json`](results/sparkdash-basalt.json) (SparkDash native `v0.10.0` `int8` & `nvfp4` + historical runs), [`results/bench-v010.json`](results/bench-v010.json) (`v0.10.0` memory footprint & optional prefill patch `basalt-bench` + KLD), [`results/bench-v071.json`](results/bench-v071.json) (`v0.7.1+` 5-config tuning sweep & 128K–229K cold prefill), and [`results/bench-v070.json`](results/bench-v070.json).

### Optional Source Patch: L2 Super-Slab Fused MoE Combine (`patches/owen-moe-fused-combine.patch`)

For users who compile from source (`INSTALL_METHOD=source PREFILL_PATCH=1 ./build.sh`) and want extra long-prompt prefill throughput, this repo includes an opt-in 16-file patch gated at runtime by `BASALT_FUSED_MOE_COMBINE=bf16`. It fuses the MoE Down projection combine directly into the residual accumulator using L2-pinned super-slabs (`G=4`, 18 MiB L2 budget) and `red.global.add.noftz.bf16x2`, expands `kMaxBatch` to `256` with a packed 4×16,384 `CUtensorMap` descriptor ring, and folds `sigm(m.sg[t])` directly into `swiglu_pair_i8`.

Measured with `basalt-bench --model Qwen4-35B-A3B-NVFP4.basalt -p 8192,16384,32768 -- --drafter dflash2 --ple-io ram --prefill 32768` (engine tok/s, 1× DGX Spark GB10):

| Variant (`basalt-bench`, `--prefill 32768`) | `pp8192` | `pp16384` | `pp32768` | 16K KLD vs Stock (`tools/distribution_agreement.py`) |
|---|---:|---:|---:|---|
| Stock Basalt `v0.10.0` (`--kv int8`) | 7,821 | 6,607 | 6,348 | reference |
| **Patched (`BASALT_FUSED_MOE_COMBINE=bf16`, `--kv int8`)** | **8,032** *(+211)* | **6,705** *(+98)* | **6,519** *(+171)* | **mean KLD `0.00896`** *(max `0.0227`, 4/4 same argmax)* |
| Stock Basalt `v0.10.0` (`--kv nvfp4`) | 7,933 | 7,130 | 6,983 | reference |
| **Patched (`BASALT_FUSED_MOE_COMBINE=bf16`, `--kv nvfp4`)** | **8,102** *(+169)* | **7,292** *(+162)* | **7,268** *(+285, +4.1%)* | same fused MoE path *(8× smaller than NVFP4 quant noise)* |

> Without `BASALT_FUSED_MOE_COMBINE=bf16` set, the patched binary falls back to Basalt's stock combine path. The default recipe keeps the official `v0.10.0` release binary untouched.

<details>
<summary>Historical SparkDash Box Captures (Basalt <code>v0.7.1+</code> baseline)</summary>

<p align="center">
  <img src="docs/img/sparkdash-qwen4-basalt-boxes.jpg" alt="Historical SparkDash native Decode and Cold Prefill benchmarks for Basalt v0.7.1+ (8935b540)" width="100%" />
</p>

| Prose Decode (`C1` / `C4` / `C8`, `v0.7.1+`) | Code Decode (`C1` / `C4` / `C8`, `v0.7.1+`) |
|---|---|
| ![SparkDash Prose Decode v0.7.1+](docs/img/sparkdash-decode-prose.jpg) | ![SparkDash Code Decode v0.7.1+](docs/img/sparkdash-decode-code.jpg) |

<p align="center">
  <img src="docs/img/sparkdash-prefill-8-16-32.jpg" alt="Historical SparkDash Cold Prefill 8K, 16K, 32K, 64K for Basalt v0.7.1+ (8935b540)" width="62%" />
</p>

</details>

## Usage & Options

```bash
# Default install: official Basalt v0.10.0 Arm64 release + prebuilt NVFP4 pack (32.0 GiB)
./build.sh

# Optional 8-bit prebuilt pack (57.6 GiB MXFP8 experts + Q8_0 projections + Q8_0 PLE)
PACK_QUANT=mxfp8 ./build.sh

# Optional source build for sm_121 (with optional fused MoE prefill patch)
INSTALL_METHOD=source ./build.sh
INSTALL_METHOD=source PREFILL_PATCH=1 ./build.sh

# Optional local pack from RadixArk/Qwen4-35B-A3B-NVFP4 (requires source install for convert.py)
INSTALL_METHOD=source PACK_SOURCE=radixark ./build.sh
INSTALL_METHOD=source PACK_SOURCE=radixark PLE_Q=q8_0 ./build.sh

# Default serve: DFlash2, int8 KV, 262K ctx, prefill=32768, ple-io=ram, 8 GiB value cache, vision=dynamic + media-cache, loopback only
./start.sh

# Fast 4-bit NVFP4 KV cache (+344 to +767 tok/s cold prefill, 28.6 GiB max elastic KV pool)
KV=nvfp4 ./start.sh

# Serve the 57.6 GiB MXFP8 pack
PACK_QUANT=mxfp8 ./start.sh

# Enable the optional prefill patch at runtime (when built with INSTALL_METHOD=source PREFILL_PATCH=1)
BASALT_FUSED_MOE_COMBINE=bf16 KV=nvfp4 ./start.sh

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
- Keep the default **`CONV_CACHE_MIB=8192` + `CONV_CACHE_EVICTION=value` + `PROMPT_CACHE_ROOT=1024`** (now page-locked in RAM in `v0.10.0`) so multi-thousand-token system prompts are reused across requests without page-fault stalls.
- Use **`temperature=0.0`** with **`reasoning_effort: "none"`** (or `chat_template_kwargs: {"enable_thinking": false}`) for fastest deterministic JSON extraction, or **`reasoning_effort: "low"`** for higher recall on subtle multi-field extractions.
- Send independent extraction sub-tasks in parallel (`C2–C8`) to leverage Basalt `v0.10.0`'s batched DFlash 2 CUDA graphs (`344–432 tok/s` Code, `268–384 tok/s` Prose).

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
| 1× DGX Spark (`sm_121`), Basalt `v0.10.0` (`a4cfc94f`, official `linux-arm64` release), `jesdga/Qwen4-35B-A3B-Basalt` NVFP4 (32.0 GiB), `--kv int8`, 262K ctx, `DRAFTER=dflash2`, `--prefill 32768`, `--ple-io ram`, 8 GiB page-locked value cache, `--vision dynamic --media-cache` | **Tested** | Primary SparkDash-benchmarked default (`120.5` / `268.0` / `383.8` Prose; `219.7` / `344.2` / `427.8` Code; `7,379`–`6,717` cold prefill 8K–64K; `basalt doctor` + live OpenAI smoke tests verified) |
| Same `v0.10.0` stack with `KV=nvfp4` | **Tested** | Full SparkDash suite (`121.3` / `267.6` / `359.5` Prose; `210.7` / `329.4` / `432.1` Code; `7,722` / `7,747` / `7,606` / `7,484` cold prefill 8K–64K; `28.6 GiB` max elastic KV pool) |
| `INSTALL_METHOD=source PREFILL_PATCH=1` (`patches/owen-moe-fused-combine.patch`, `BASALT_FUSED_MOE_COMBINE=bf16`) | **Tested** | `basalt-bench` + 16K KLD verified (`+98` to `+285 tok/s` prefill @ `--prefill 32768`, mean KLD `0.00896`, 4/4 same argmax) |
| `PACK_QUANT=mxfp8` (`Qwen4-35B-A3B-MXFP8.basalt`, 57.6 GiB) | **Untested here** | Supported by `build.sh`/`start.sh` and upstream Basalt `v0.10.0`; not yet SparkDash-benchmarked on Spark here |
| Full 1M context (`CONTEXT=1048576`) | **Untested here** | Supported upstream by Basalt; verified up to 229K cold prefill on `v0.7.1+` |
| Video input (`--video-max-tokens`) | **Untested here** | Supported upstream by Basalt; static image input verified live |

## Credits & Deepest Acknowledgements

> **Standing on the shoulders of giants.** This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report — **zero model weights and zero inference-engine code are authored or hosted here.** Please read [`CREDITS.md`](CREDITS.md) for the complete acknowledgements, links, and upstream licenses.

- **[Jesús Gulfo (`jesdga95`) — Basalt](https://github.com/jesdga95/basalt)** ([basaltllm.com](https://basaltllm.com) · [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga)) — creator of the native `sm_121` CUDA inference engine (`v0.10.0`, commit `a4cfc94f`) and the prebuilt [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) NVFP4 & MXFP8 packs.
- **[NInfer (`Neroued/ninfer`)](https://github.com/Neroued/ninfer)** *(Apache 2.0)*, **[Infernix (`Wallawalla47/Infernix`)](https://github.com/Wallawalla47/Infernix)** *(Ian Ranson & contributors, Apache 2.0)*, **[ingine-batch (`satellitedown/ingine-batch`)](https://github.com/satellitedown/ingine-batch)** *(Apache 2.0)*, and **Basalt `v0.7.1`–`v0.10.0` community contributors** — upstream Blackwell CUDA kernel designs and server enhancements credited inside Basalt's [`THIRD_PARTY_LICENSES`](https://github.com/jesdga95/basalt/blob/a4cfc94f/THIRD_PARTY_LICENSES) and release changelogs.
- **[Qwen Team (Alibaba Cloud)](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — creators of `Qwen/Qwen4-35B-A3B` (Apache 2.0), the hybrid GDN + QSA + PLE architecture, native 1M context, MTP layer, and official `encoding_qwen4.py` protocol.
- **[RadixArk](https://huggingface.co/RadixArk)** — creators of the DFlash 2 block drafter ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) and calibrated NVFP4 checkpoint ([`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)).
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [@MiaAI_lab](https://x.com/MiaAI_lab)) — creators of **SparkDash**, the DGX Spark monitoring & native Decode/Prefill benchmark suite used for every speed measurement in this repository.
- **[vLLM](https://github.com/vllm-project/vllm)**, **[SGLang / LMSYS](https://github.com/sgl-project/sglang)**, **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**, **[ggml / `llama.cpp`](https://github.com/ggml-org/llama.cpp)**, **[NVIDIA CUDA / ModelOpt](https://developer.nvidia.com/cuda-toolkit)**, **[Astral `uv`](https://github.com/astral-sh/uv)**, and **[Mario Zechner / `pi-mono`](https://github.com/badlogic/pi-mono)**.

## License

Wrapper scripts, optional patch, and documentation in this repository are MIT-licensed ([`LICENSE`](LICENSE)). Upstream models, drafters, and Basalt remain strictly under their respective upstream licenses. Not affiliated with or endorsed by any upstream organization.

# Credits, Acknowledgements & Upstream Licenses

> **Standing on the shoulders of giants.**
> This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report for running Qwen4-35B-A3B on a single NVIDIA DGX Spark. **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero inference-engine code are authored or hosted here** (only an optional, opt-in community diff under `patches/`). Every ounce of engineering credit belongs to the remarkable creators and open-source communities below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Jesús Gulfo (`jesdga95`) — Creator of [Basalt](https://github.com/jesdga95/basalt) & [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
This recipe achieves **120.5–219.7 tok/s C1**, **268.0–344.2 tok/s C4**, **383.8–427.8 tok/s C8** (and **432.1 tok/s** Code C8 with `--kv nvfp4`), and **6,717–7,379 tok/s (`--kv int8`) / 7,484–7,747 tok/s (`--kv nvfp4`) cold prefill** (8K–64K) on a single 273 GB/s DGX Spark because of **[Basalt](https://github.com/jesdga95/basalt)** (`v0.10.0`, commit `a4cfc94f`, MIT License, Copyright © 2026 Jesús Gulfo) — an extraordinary piece of native Blackwell (`sm_121` / `sm_120`) CUDA engineering:
- Official prebuilt `linux-arm64` release archives (`basalt-v0.10.0-linux-arm64.tar.gz`) with static CUDA runtime, `uv sync --locked` environment management, and `basalt doctor` preflight diagnostics
- Prebuilt GPTQ error-feedback calibrated [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) packs: both `Qwen4-35B-A3B-NVFP4.basalt` (32.0 GiB: `dense_i8`, `hc_fp8`, `head_i8`, signed least-squares `IQ4_NL` PLE, embedded DFlash2, MTP, vision) and `Qwen4-35B-A3B-MXFP8.basalt` (57.6 GiB: MXFP8 routed experts, `Q8_0` dense projections, `Q8_0` PLE)
- Compact integrated GPU (`SM <= 64`, DGX Spark GB10) persistent bulk-copy NVFP4 decode tiles, 6-bit screened bit-plane `head_i8`, sliced Q8 MMA staging, PDL-chained combine & `gdn_commit_lazy` scheduling, batched DFlash2 CUDA graph capture, and solo DFlash2 PLE anchor prefetch
- Direct-decode split-D NVFP4 KV prefill attention (`--kv nvfp4`), PDL-launched split-D union walk, GPU-driver hugepage RAM pinning for `--ple-io ram`, page-locked parked conversation cache (`--conversation-cache-mib`), elastic KV pooling (`--kv-pool`), dynamic vision with `--media-cache`, full respelled long-agent conversation resume past 131K, and native OpenAI/Anthropic APIs

If this recipe helps you, please consider supporting **Jesús Gulfo** directly:
- **Repository:** [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt)
- **Website:** [basaltllm.com](https://basaltllm.com)
- **Prebuilt Packs:** [huggingface.co/jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
- **Sponsor:** [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga) · [Discord](https://discord.gg/HMakYWw9G6)

### 2. Qwen Team (Alibaba Cloud) — Creators of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
Deepest gratitude to the **Qwen Team** for releasing **`Qwen4-35B-A3B`** under Apache 2.0 — pioneering the hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) + Per-Layer N-gram Embedding (PLE) architecture, native 1M context window, native MTP layer, multimodal vision encoder, and the official `encoding_qwen4.py` chat/tool protocol.
- **Model:** [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 3. RadixArk — Creators of [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) & [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
Special thanks to **RadixArk** for two breakthroughs that make Qwen4-35B-A3B both near-BF16 accurate and blisteringly fast on Blackwell hardware:
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — the 0.8 GB DFlash 2 block speculative drafter embedded directly into the `.basalt` pack, delivering **7,379–7,747 tok/s** cold prefill and **219.7 / 344.2 / 427.8 tok/s** Code C1/C4/C8 decode on Basalt `v0.10.0`.
- **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — calibrated NVFP4 routed experts supported directly via `INSTALL_METHOD=source PACK_SOURCE=radixark ./build.sh` (including optional `PLE_Q=q8_0`).

### 4. Mia's AI Lab (`MiaAI-Lab` / `@MiaAI_lab`) — Creators of SparkDash
Heartfelt thanks to **Mia's AI Lab** for creating **SparkDash**, the DGX Spark monitoring and native Decode/Prefill benchmark suite used for every speed table and benchmark capture in this repository, and for their tireless open-source work advancing the DGX Spark GB10 community:
- **GitHub:** [github.com/MiaAI-Lab](https://github.com/MiaAI-Lab)
- **Support / Follow:** [GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [X (`@MiaAI_lab`)](https://x.com/MiaAI_lab)

---

## Upstream Kernel & Server Contributors Credited Inside Basalt (`v0.7.1` – `v0.10.0`)

The prefill, batch-decode, and server improvements in Basalt `v0.10.0` build on open-source Blackwell CUDA kernel work and community PRs credited in Basalt's [`THIRD_PARTY_LICENSES`](https://github.com/jesdga95/basalt/blob/a4cfc94f/THIRD_PARTY_LICENSES) and release changelogs ([`docs/changelog/0.7.2.md`](https://github.com/jesdga95/basalt/blob/a4cfc94f/docs/changelog/0.7.2.md) through [`0.10.0.md`](https://github.com/jesdga95/basalt/blob/a4cfc94f/docs/changelog/0.10.0.md)):
- **[NInfer (`Neroued/ninfer`)](https://github.com/Neroued/ninfer)** *(Apache License 2.0)* — Blackwell kernel designs adapted by Basalt for the INT8 W8A8 prompt GEMMs (`i8_gemm.cu`), NVFP4 TMA MoE kernels (`moe_fp4.cu`, `expert_tma.cuh`), fused prefill hyper-connection passes, GDN prompt chunk recurrence, block-union QSA sparse attention & indexer, DFlash 2 fused top-k head & Q8 projections, and batch speculative cost model.
- **[Infernix (`Wallawalla47/Infernix`)](https://github.com/Wallawalla47/Infernix)** *(Ian Ranson and contributors, Apache License 2.0)* — grouped NVFP4 expert GEMM, FP8 E4M3 prompt-chunk TMA GEMM (`fp8_gemm.cu`), chunked GDN recurrence, and INT8 prompt attention designs adapted in Basalt.
- **[ingine-batch (`satellitedown/ingine-batch`)](https://github.com/satellitedown/ingine-batch)** *(Apache License 2.0)* — batched NVFP4 grouped MMA expert tile design (`nvfp4_grouped_mma.cuh`).
- **Basalt `v0.7.1`–`v0.10.0` community contributors** — including `@aleka07` & `@dajiaohuang` (compact SM <= 64 / DGX Spark persistent bulk-copy NVFP4 decode tiles), `@rezin77` (wide-window `hc_fp8` / `x2048` / `Q8_0` MMA kernels, `gdn_commit_lazy` fork, folded-tail expert loan return), `@giveen` (direct-decode split-D NVFP4 KV prefill, union cap, MCP & server fixes), `@xyehya` (split-D past 32K, shared-expert tile fusion, `--draft-vocab`, long-conversation resume), `@saddestmartian` & `@starryuchuu` (batched DFlash2 CUDA graph capture & GQA warmup), `@dagnarf` (solo DFlash2 PLE anchor prefetch), `@woodsonl` (lone-request RAM-expert decode, verify warmup, selective CPU expert rows), `Mayank` (page-locked parked conversation cache), `@indicozy`, `@HyacinthLo`, `@christopherohit`, `@kieumy2870`, `@fukc-gihtub`, `@Ze1enyy`, `@MarrasFederico`, `@PierpaoloPernici`, `@chang110`, `@ibra315-alt`, `@premyamv`, and all contributors listed in Basalt's release notes.

---

## Ecosystem, Reference Baselines & Tooling

- **[vLLM Project](https://github.com/vllm-project/vllm)** — day-0 `vllm/vllm-openai:qwen4` container used as the apples-to-apples SparkDash reference baseline on DGX Spark GB10.
- **[SGLang / LMSYS](https://github.com/sgl-project/sglang)** & **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** — Qwen4 serving cookbooks, DFlash2 ecosystem support, and Blackwell kernel research.
- **[ggml & `llama.cpp` community](https://github.com/ggml-org/llama.cpp)** — foundational `IQ4_NL`, `Q6_K`, and `Q8_0` block quantization formats, grammar engine, and Arm64/NEON heritage (see Basalt's `THIRD_PARTY_LICENSES`).
- **[NVIDIA CUDA Toolkit & Model Optimizer](https://developer.nvidia.com/cuda-toolkit)** — CUDA 13, Blackwell `sm_121` FP4/FP8/INT8 Tensor Core architecture, and NVFP4 quantization tooling.
- **[Astral `uv`](https://github.com/astral-sh/uv)** — fast Python environment manager used by Basalt `v0.10.0`'s locked `pyproject.toml`/`uv.lock`.
- **[Mario Zechner & `pi-mono`](https://github.com/badlogic/pi-mono)** — `@mariozechner/pi-coding-agent`, the open-source CLI agent client verified with this recipe.

---

## Non-Affiliation Notice & Licenses

- This repository is an independent, unofficial community recipe. It is **not affiliated with, sponsored by, or endorsed by** Jesús Gulfo, Alibaba Cloud / Qwen, RadixArk, Mia's AI Lab, NInfer, Infernix, ingine-batch, NVIDIA, vLLM, LMSYS, Astral, or `pi-mono`.
- The wrapper scripts (`build.sh`, `start.sh`, `stop.sh`), optional patch (`patches/owen-moe-fused-combine.patch`), and documentation in this repository are released under the [MIT License](LICENSE).
- `Qwen/Qwen4-35B-A3B`, `jesdga/Qwen4-35B-A3B-Basalt`, `RadixArk/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-Dflash2`, and `jesdga95/basalt` (including its `THIRD_PARTY_LICENSES`) remain strictly governed by their respective upstream licenses.

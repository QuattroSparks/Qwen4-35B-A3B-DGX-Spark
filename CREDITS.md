# Credits, Acknowledgements & Upstream Licenses

> **Standing on the shoulders of giants.**
> This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report for running Qwen4-35B-A3B on a single NVIDIA DGX Spark. **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero inference-engine kernels are authored or hosted here.** Every ounce of engineering credit belongs to the remarkable creators and open-source communities below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Jesús Gulfo (`jesdga95`) — Creator of [Basalt](https://github.com/jesdga95/basalt) & [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
This recipe achieves **114.2–173.8 tok/s C1**, **207.3–275.9 tok/s C4**, **296.0–353.1 tok/s C8** (peak **316.3** Prose / **379.8** Code C8), and **6,573–6,859 tok/s cold prefill** (8K–64K; **6,332** @ 128K, **5,797** @ 229K) on a single 273 GB/s DGX Spark because of **[Basalt](https://github.com/jesdga95/basalt)** (`v0.7.1+`, commit `8935b540`, MIT License, Copyright © 2026 Jesús Gulfo) — an extraordinary piece of native Blackwell (`sm_121` / `sm_120`) CUDA engineering:
- Native `qwen4exp` engine compiled specifically for DGX Spark GB10 (`sm_121`)
- Prebuilt GPTQ error-feedback calibrated [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) pack (`dense_i8` INT8 dense projections, `hc_fp8` FP8 hyper-connections, `head_i8` INT8 248K `lm_head`, signed least-squares `IQ4_NL` n-gram PLE table, embedded DFlash2, MTP, and vision tower)
- GPU-driver hugepage RAM pinning for `--ple-io ram` (`8935b540`), eliminating `RLIMIT_MEMLOCK` limits
- PDL-launched DFlash2 drafter + overlapped solo commit, wide-window pipelined INT8 MMA batching, lean segmented batch GDN recurrence, and bitwise batch identity across 1–64 slots
- Dedicated prompt scratch buffers, zero-doorbell CUDA graphs, elastic `int8` KV pooling (`48.3 GiB` max across 16 slots), value-evicted conversation prefix caching, dynamic vision encoding, and native Qwen4 `encoding_qwen4.py` OpenAI/Anthropic APIs

If this recipe helps you, please consider supporting **Jesús Gulfo** directly:
- **Repository:** [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt)
- **Website:** [basalt.jgulfo.com](https://basalt.jgulfo.com)
- **Prebuilt Pack:** [huggingface.co/jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
- **Sponsor:** [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga) · [Discord](https://discord.gg/HMakYWw9G6)

### 2. Qwen Team (Alibaba Cloud) — Creators of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
Deepest gratitude to the **Qwen Team** for releasing **`Qwen4-35B-A3B`** under Apache 2.0 — pioneering the hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) + Per-Layer N-gram Embedding (PLE) architecture, native 1M context window, native MTP layer, multimodal vision encoder, and the official `encoding_qwen4.py` chat/tool protocol.
- **Model:** [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 3. RadixArk — Creators of [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) & [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
Special thanks to **RadixArk** for two breakthroughs that make Qwen4-35B-A3B both near-BF16 accurate and blisteringly fast on Blackwell hardware:
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — the 0.8 GB DFlash 2 block speculative drafter embedded directly into the `.basalt` pack, delivering both **6,859 tok/s** cold prefill (no extra MTP layer prefill) and **173.8 / 275.9 / 353.1 tok/s** Code C1/C4/C8 decode.
- **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — calibrated NVFP4 routed experts supported directly via `PACK_SOURCE=radixark ./build.sh` (including optional `PLE_Q=q8_0`).

### 4. Mia's AI Lab (`MiaAI-Lab` / `@MiaAI_lab`) — Creators of SparkDash
Heartfelt thanks to **Mia's AI Lab** for creating **SparkDash**, the DGX Spark monitoring and native Decode/Prefill benchmark suite used for every speed table and benchmark box screenshot in this repository, and for their tireless open-source work advancing the DGX Spark GB10 community:
- **GitHub:** [github.com/MiaAI-Lab](https://github.com/MiaAI-Lab)
- **Support / Follow:** [GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [X (`@MiaAI_lab`)](https://x.com/MiaAI_lab)

---

## Upstream Kernel & Server Contributors Credited Inside Basalt `v0.7.1+`

The prefill, batch-decode, and server improvements in Basalt `v0.7.1+` directly build on open-source Blackwell CUDA kernel work and PRs credited in Basalt's [`THIRD_PARTY_LICENSES`](https://github.com/jesdga95/basalt/blob/8935b540/THIRD_PARTY_LICENSES) and [`docs/changelog/0.7.1.md`](https://github.com/jesdga95/basalt/blob/8935b540/docs/changelog/0.7.1.md):
- **[NInfer (`Neroued/ninfer`)](https://github.com/Neroued/ninfer)** *(Apache License 2.0)* — Blackwell kernel designs adapted by Basalt for the INT8 W8A8 prompt GEMMs (`i8_gemm.cu`), NVFP4 TMA MoE kernels (`moe_fp4.cu`, `expert_tma.cuh`), fused prefill hyper-connection passes, GDN prompt chunk recurrence, block-union QSA sparse attention & indexer, DFlash 2 fused top-k head & Q8 projections, and batch speculative cost model.
- **[Infernix (`Wallawalla47/Infernix`)](https://github.com/Wallawalla47/Infernix)** *(Ian Ranson and contributors, Apache License 2.0)* — grouped NVFP4 expert GEMM, FP8 E4M3 prompt-chunk TMA GEMM (`fp8_gemm.cu`), chunked GDN recurrence, and INT8 prompt attention designs adapted in Basalt.
- **[ingine-batch (`satellitedown/ingine-batch`)](https://github.com/satellitedown/ingine-batch)** *(Apache License 2.0)* — batched NVFP4 grouped MMA expert tile design (`nvfp4_grouped_mma.cuh`).
- **Basalt `v0.7.1+` PR contributors** — including `@chang110` (value-evicted conversation cache), `@ibra315-alt` (`reasoning_tokens` in `/v1/chat/completions` usage), `@premyamv` (Qwen4 required `tool_choice` prefix), `@xyehya` (DFlash 2 head top-k design), and all contributors listed in Basalt's `v0.7.1` changelog.

---

## Ecosystem, Reference Baselines & Tooling

- **[vLLM Project](https://github.com/vllm-project/vllm)** — day-0 `vllm/vllm-openai:qwen4` container used as the apples-to-apples SparkDash reference baseline on DGX Spark GB10.
- **[SGLang / LMSYS](https://github.com/sgl-project/sglang)** & **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** — Qwen4 serving cookbooks, DFlash2 ecosystem support, and Blackwell kernel research.
- **[ggml & `llama.cpp` community](https://github.com/ggml-org/llama.cpp)** — foundational `IQ4_NL`, `Q6_K`, and `Q8_0` block quantization formats, grammar engine, and Arm64/NEON heritage (see Basalt's `THIRD_PARTY_LICENSES`).
- **[NVIDIA CUDA Toolkit & Model Optimizer](https://developer.nvidia.com/cuda-toolkit)** — CUDA 13.0, Blackwell `sm_121` FP4/FP8/INT8 Tensor Core architecture, and NVFP4 quantization tooling.
- **[Mario Zechner & `pi-mono`](https://github.com/badlogic/pi-mono)** — `@mariozechner/pi-coding-agent`, the open-source CLI agent client verified with this recipe.

---

## Non-Affiliation Notice & Licenses

- This repository is an independent, unofficial community recipe. It is **not affiliated with, sponsored by, or endorsed by** Jesús Gulfo, Alibaba Cloud / Qwen, RadixArk, Mia's AI Lab, NInfer, Infernix, ingine-batch, NVIDIA, vLLM, LMSYS, or `pi-mono`.
- The wrapper scripts (`build.sh`, `start.sh`, `stop.sh`) and documentation in this repository are released under the [MIT License](LICENSE).
- `Qwen/Qwen4-35B-A3B`, `jesdga/Qwen4-35B-A3B-Basalt`, `RadixArk/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-Dflash2`, and `jesdga95/basalt` (including its `THIRD_PARTY_LICENSES`) remain strictly governed by their respective upstream licenses.

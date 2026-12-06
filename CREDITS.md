# Credits, Acknowledgements & Upstream Licenses

> **Standing on the shoulders of giants.**
> This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report for running Qwen4-35B-A3B on a single NVIDIA DGX Spark. **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero inference-engine kernels are authored or hosted here.** Every ounce of engineering credit belongs to the remarkable creators and open-source communities below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Jesús Gulfo (`jesdga95`) — Creator of [Basalt](https://github.com/jesdga95/basalt)
This recipe only achieves **100.0–156.5 tok/s C1**, **209.5–243.4 tok/s C4**, **288.2–328.5 tok/s C8**, and **6,632–6,955 tok/s cold prefill** (8K–64K; **6,286** @ 128K, **5,371** @ 256K) on a single 273 GB/s DGX Spark because of **[Basalt](https://github.com/jesdga95/basalt)** (`v0.7.0+`, commit `c4beef5`, MIT License, Copyright © 2026 Jesús Gulfo) — an extraordinary piece of native Blackwell (`sm_121` / `sm_120`) CUDA engineering:
- Native `qwen4exp` engine compiled specifically for DGX Spark GB10 (`sm_121`)
- One-copy `v0.7.0` `.basalt` pack format (`dense_i8` INT8 dense projections, `hc_fp8` FP8 hyper-connections, `head_i8` INT8 248K `lm_head`, `IQ4_NL` n-gram PLE table with `--ple-io ram`, and verbatim calibrated RadixArk NVFP4 routed experts)
- Dedicated prompt scratch buffers (zero expert slot borrowing), zero-doorbell CUDA graphs, continuous batching scheduler, and elastic `int8` KV pooling (`4.19M` cells across 16 slots)
- Seamless embedded DFlash2 block drafter (`--drafter dflash2`) and built-in MTP (`--drafter mtp --spec 8` + mapped `qwen4-mtp.txt` draft vocabulary) in a single `.basalt` pack, bitwise-exact under greedy decoding
- Native Qwen4 `encoding_qwen4.py` chat, tool-calling, and reasoning frontend (OpenAI + Anthropic APIs)

If this recipe helps you, please consider supporting **Jesús Gulfo** directly:
- **Repository:** [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt)
- **Website:** [basalt.jgulfo.com](https://basalt.jgulfo.com)
- **Sponsor:** [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga) · [Discord](https://discord.gg/HMakYWw9G6)

### 2. Qwen Team (Alibaba Cloud) — Creators of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
Deepest gratitude to the **Qwen Team** for releasing **`Qwen4-35B-A3B`** under Apache 2.0 — pioneering the hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) + Per-Layer N-gram Embedding (PLE) architecture, native 1M context window, native MTP layer, and the official `encoding_qwen4.py` chat/tool protocol.
- **Model:** [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 3. RadixArk — Creators of [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) & [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
Special thanks to **RadixArk** for two breakthroughs that make Qwen4-35B-A3B both near-BF16 accurate and blisteringly fast on Blackwell hardware:
- **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — calibrated NVFP4 routed experts (achieving KLD `0.0196`, median `0.0027`, Top-1 `95.69%`, and PPL ratio `1.0009` vs BF16, and matching BF16 identically on AIME 2025).
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — the 0.8 GB DFlash 2 block speculative drafter embedded directly into the `.basalt` pack, delivering both **6,955 tok/s** cold prefill (no extra MTP layer prefill) and **156.5 / 243.4 / 328.5 tok/s** Code C1/C4/C8 decode.

### 4. Mia's AI Lab (`MiaAI-Lab` / `@MiaAI_lab`) — Creators of SparkDash
Heartfelt thanks to **Mia's AI Lab** for creating **SparkDash**, the DGX Spark monitoring and native Decode/Prefill benchmarking suite used for every speed table and benchmark box screenshot in this repository, and for their tireless open-source work advancing the DGX Spark GB10 community:
- **GitHub:** [github.com/MiaAI-Lab](https://github.com/MiaAI-Lab)
- **Support / Follow:** [GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [X (`@MiaAI_lab`)](https://x.com/MiaAI_lab)

---

## Upstream Kernel Authors Credited Inside Basalt `v0.7.0+`

The massive prefill and batch-decode jump in Basalt `v0.7.0+` directly builds on open-source Blackwell CUDA kernel work credited in Basalt's [`THIRD_PARTY_LICENSES`](https://github.com/jesdga95/basalt/blob/c4beef5/THIRD_PARTY_LICENSES):
- **[NInfer (`Neroued/ninfer`)](https://github.com/Neroued/ninfer)** *(Apache License 2.0)* — Blackwell kernel designs adapted by Basalt for the INT8 W8A8 prompt GEMMs (`i8_gemm.cu`), NVFP4 TMA MoE kernels (`moe_fp4.cu`, `expert_tma.cuh`), fused prefill hyper-connection passes (`hc_read_kernel` / `gr_up_mix_q_kernel`), GDN prompt chunk recurrence (`gdn_prompt.cu`), block-union QSA sparse attention & indexer, DFlash 2 fused top-k head & Q8 projections, and batch speculative cost model.
- **[Infernix (`Wallawalla47/Infernix`)](https://github.com/Wallawalla47/Infernix)** *(Ian Ranson and contributors, Apache License 2.0)* — grouped NVFP4 expert GEMM, FP8 E4M3 prompt-chunk TMA GEMM (`fp8_gemm.cu`), chunked GDN recurrence, and INT8 prompt attention designs adapted in Basalt.
- **[ingine-batch (`satellitedown/ingine-batch`)](https://github.com/satellitedown/ingine-batch)** *(Apache License 2.0)* — batched NVFP4 grouped MMA expert tile design (`nvfp4_grouped_mma.cuh`).
- **`xyehya` & Basalt community contributors** — DFlash 2 head top-k over draft-vocabulary + context rows design and continuous contributions to `jesdga95/basalt`.

---

## Ecosystem, Reference Baselines & Tooling

- **[vLLM Project](https://github.com/vllm-project/vllm)** — day-0 `vllm/vllm-openai:qwen4` container used as the apples-to-apples SparkDash reference baseline on DGX Spark GB10 (and scheduler inspiration for Basalt's continuous batcher).
- **[SGLang / LMSYS](https://github.com/sgl-project/sglang)** & **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** — Qwen4 serving cookbooks, DFlash2 ecosystem support, and Blackwell kernel research.
- **[ggml & `llama.cpp` community](https://github.com/ggml-org/llama.cpp)** — foundational `IQ4_NL`, `Q6_K`, and `Q8_0` block quantization formats, grammar engine, and Arm64/NEON heritage (see Basalt's `THIRD_PARTY_LICENSES`).
- **[NVIDIA CUDA Toolkit & Model Optimizer](https://developer.nvidia.com/cuda-toolkit)** — CUDA 13.0, Blackwell `sm_121` FP4/FP8/INT8 Tensor Core architecture, and NVFP4 quantization tooling.
- **[Mario Zechner & `pi-mono`](https://github.com/badlogic/pi-mono)** — `@mariozechner/pi-coding-agent`, the open-source CLI agent client verified with this recipe.

---

## Non-Affiliation Notice & Licenses

- This repository is an independent, unofficial community recipe. It is **not affiliated with, sponsored by, or endorsed by** Jesús Gulfo, Alibaba Cloud / Qwen, RadixArk, Mia's AI Lab, NInfer, Infernix, ingine-batch, NVIDIA, vLLM, LMSYS, or `pi-mono`.
- The wrapper scripts (`build.sh`, `start.sh`, `stop.sh`) and documentation in this repository are released under the [MIT License](LICENSE).
- `Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-Dflash2`, and `jesdga95/basalt` (including its `THIRD_PARTY_LICENSES`) remain strictly governed by their respective upstream licenses.

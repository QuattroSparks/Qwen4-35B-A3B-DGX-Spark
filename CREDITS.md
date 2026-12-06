# Credits, Acknowledgements & Upstream Licenses

> **Standing on the shoulders of giants.**
> This repository is strictly an unofficial, lightweight community wrapper and SparkDash benchmark report for running Qwen4-35B-A3B on a single NVIDIA DGX Spark. **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero inference-engine kernels are authored or hosted here.** Every ounce of engineering credit belongs to the remarkable creators and open-source communities below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Jesús Gulfo (`jesdga95`) — Creator of [Basalt](https://github.com/jesdga95/basalt)
This recipe only achieves **97.8–135.7 tok/s C1**, **151.4–171.6 tok/s C4**, and **3,965–4,354 tok/s cold prefill** on a single 273 GB/s DGX Spark because of **[Basalt](https://github.com/jesdga95/basalt)** (`v0.6.2`, commit `8d6b695`, MIT License, Copyright © 2026 Jesús Gulfo) — an extraordinary piece of native Blackwell (`sm_121` / `sm_120`) CUDA engineering:
- Native `qwen4exp` kernels compiled specifically for DGX Spark GB10 (`sm_121`)
- Zero-doorbell CUDA graphs and elastic `int8` KV pooling (`4.19M` cells across 16 slots)
- Verbatim RadixArk NVFP4 routed-expert execution combined with Q6_K/Q8_0 dense & 248K `lm_head` quantization and SSD-streamed Q8_0 PLE tables
- Pruned 2-tier MTP draft vocabulary (`data/draft-vocab/qwen4-mtp.txt`) and seamless embedded DFlash2 drafter support in a single `.basalt` pack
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
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — the 0.8 GB DFlash 2 block speculative drafter embedded directly into the `.basalt` pack for instant `DRAFTER=dflash2` switching.

### 4. Jason Titus (`@sliderforthewin` / `jasontitus`) — Creator of [`Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) & [`loopedqwen`](https://github.com/jasontitus/loopedqwen)
Huge thanks to **Jason Titus** for training and open-sourcing the **`Looped-Qwen4-35B-A3B`** open-channel pure-recurrence adapter under the MIT License (`0` layer LoRAs, `100%` untouched base weights, `T=2`/`T=3` middle-layer recurrence on `L12..27` + optional `LoopCD-Hidden`) along with the zero-fork `vllm_looped_qwen38` CUDA plugin and Qwen4 vLLM optimization playbook:
- **Adapter Checkpoint:** [huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
- **Plugin & Trainer:** [github.com/jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) · [github.com/jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)

### 5. Mia's AI Lab (`MiaAI-Lab` / `@MiaAI_lab`) — Creators of SparkDash
Heartfelt thanks to **Mia's AI Lab** for creating **SparkDash**, the DGX Spark monitoring and native Decode/Prefill benchmarking suite used for every speed table and benchmark box screenshot in this repository, and for their tireless open-source work advancing the DGX Spark GB10 community:
- **GitHub:** [github.com/MiaAI-Lab](https://github.com/MiaAI-Lab)
- **Support / Follow:** [GitHub Sponsors](https://github.com/sponsors/MiaAI-Lab) · [X (`@MiaAI_lab`)](https://x.com/MiaAI_lab)

---

## Ecosystem, Reference Baselines & Tooling

- **[vLLM Project](https://github.com/vllm-project/vllm)** — day-0 `vllm/vllm-openai:qwen4` container used as the apples-to-apples SparkDash reference baseline on DGX Spark GB10.
- **[SGLang / LMSYS](https://github.com/sgl-project/sglang)** & **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** — Qwen4 serving cookbooks, DFlash2 ecosystem support, and Blackwell kernel research.
- **[ggml & `llama.cpp` community](https://github.com/ggml-org/llama.cpp)** — foundational `Q6_K` and `Q8_0` block quantization formats and Arm64/NEON heritage (see Basalt's `THIRD_PARTY_LICENSES`).
- **[NVIDIA CUDA Toolkit & Model Optimizer](https://developer.nvidia.com/cuda-toolkit)** — CUDA 13.0, Blackwell `sm_121` FP4/FP8 Tensor Core architecture, and NVFP4 quantization tooling.
- **[Mario Zechner & `pi-mono`](https://github.com/badlogic/pi-mono)** — `@mariozechner/pi-coding-agent`, the open-source CLI agent client verified with this recipe.

---

## Non-Affiliation Notice & Licenses

- This repository is an independent, unofficial community recipe. It is **not affiliated with, sponsored by, or endorsed by** Jesús Gulfo, Alibaba Cloud / Qwen, RadixArk, Jason Titus (`sliderforthewin`), Mia's AI Lab, NVIDIA, vLLM, LMSYS, or `pi-mono`.
- The wrapper scripts (`build.sh`, `start.sh`, `stop.sh`, `start-vllm-looped.sh`) and documentation in this repository are released under the [MIT License](LICENSE).
- `Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `sliderforthewin/Looped-Qwen4-35B-A3B`, `jasontitus/loopedqwen`, and `jesdga95/basalt` (including its `THIRD_PARTY_LICENSES`) remain strictly governed by their respective upstream licenses.

# CLAUDE.md

Read and follow [`AGENTS.md`](AGENTS.md) in full before running any commands or making edits.

Quick summary for AI coding agents:
1. Run the preflight check (`nvidia-smi`, `python3`, `>= 40 GB` free disk for NVFP4 default / `>= 65 GB` for MXFP8 / `>= 95 GB` for `PACK_SOURCE=radixark`, `>= 55 GiB` free RAM; `nvcc` + `cmake` only needed for `INSTALL_METHOD=source`).
2. Run `./build.sh` to install the official Basalt `v0.10.0` (`a4cfc94f`) `linux-arm64` release archive (SHA-256 verified), run `uv sync --locked` + `basalt doctor`, and fetch the prebuilt 32.0 GiB `jesdga/Qwen4-35B-A3B-Basalt` NVFP4 pack. Optional flags: `PACK_QUANT=mxfp8` (57.6 GiB 8-bit pack), `INSTALL_METHOD=source` (compile `sm_121` from source), `INSTALL_METHOD=source PREFILL_PATCH=1` (apply optional `patches/owen-moe-fused-combine.patch`), or `INSTALL_METHOD=source PACK_SOURCE=radixark` (pack locally from `RadixArk/Qwen4-35B-A3B-NVFP4`).
3. Run `./start.sh` (binds `127.0.0.1:8000`, `DRAFTER=dflash2`, `--kv int8`, `--max-context 262144`, `--prefill 32768`, `--ple-io ram`, 8 GiB value-evicted conversation cache, `--vision dynamic --media-cache`). Use `KV=nvfp4` for faster prefill (+344 to +767 tok/s) and 2× smaller KV cache, or `PACK_QUANT=mxfp8`, `DRAFTER=mtp`, `PLE_IO=direct`, `VISION=off`, `CONV_CACHE_MIB=0`.
4. Verify `/v1/models` shows `"loaded"` and run the live smoke tests (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort="low"`, plus `reasoning_effort="none"` JSON check).
5. Never expose `0.0.0.0` without explicit user confirmation, and never commit private paths, IPs, credentials, or patient data.

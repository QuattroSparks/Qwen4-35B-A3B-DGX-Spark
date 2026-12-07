# CLAUDE.md

Read and follow [`AGENTS.md`](AGENTS.md) in full before running any commands or making edits.

Quick summary for AI coding agents:
1. Run the preflight check (`nvidia-smi`, `nvcc`, `cmake`, `python3`, `>= 40 GB` free disk for prebuilt default or `>= 95 GB` for `PACK_SOURCE=radixark`, `>= 35 GiB` free RAM).
2. Run `./build.sh` to clone & compile `jesdga95/basalt` (`8935b540` / `v0.7.1+`, `sm_121`, `-DBASALT_MODELS=qwen4exp`), create `./venv`, and fetch the prebuilt 32.0 GiB `jesdga/Qwen4-35B-A3B-Basalt` pack (GPTQ NVFP4 + signed `IQ4_NL` PLE + `dense_i8` + `hc_fp8` + `head_i8` + DFlash2 + MTP + vision). Use `PACK_SOURCE=radixark` (optionally `PLE_Q=q8_0`) to pack locally from `RadixArk/Qwen4-35B-A3B-NVFP4`.
3. Run `./start.sh` (binds `127.0.0.1:8000`, `DRAFTER=dflash2`, `--kv int8`, `--max-context 262144`, `--prefill 32768`, `--ple-io ram`, 8 GiB value-evicted conversation cache, `--vision dynamic`). Use `DRAFTER=mtp`, `PLE_IO=direct`, `VISION=off`, or `CONV_CACHE_MIB=0` to override.
4. Verify `/v1/models` shows `"loaded"` and run the live smoke tests (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort="low"`, plus `enable_thinking: false` JSON check).
5. Never expose `0.0.0.0` without explicit user confirmation, and never commit private paths, IPs, credentials, or patient data.

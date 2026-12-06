# CLAUDE.md

Read and follow [`AGENTS.md`](AGENTS.md) in full before running any commands or making edits.

Quick summary for AI coding agents:
1. Run the preflight check (`nvidia-smi`, `nvcc`, `cmake`, `python3`, `>= 95 GB` free disk, `>= 30 GiB` free RAM).
2. Run `./build.sh` to clone & compile `jesdga95/basalt` (`c4beef5`, `sm_121`, `-DBASALT_MODELS=qwen4exp`), create `./venv`, download `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`, and pack the one-copy `Qwen4-35B-A3B-RadixArk-NVFP4.basalt` (`dense_i8` + `hc_fp8` + `head_i8` + `IQ4_NL` PLE + DFlash2 + MTP).
3. Run `./start.sh` (binds `127.0.0.1:8000`, `DRAFTER=dflash2`, `--kv int8`, `--max-context 262144`, `--prefill 32768`, `--ple-io ram`). Use `DRAFTER=mtp ./start.sh` to switch to built-in MTP (`--spec 8`) or `PLE_IO=direct ./start.sh` to stream PLE from NVMe.
4. Verify `/v1/models` shows `"loaded"` and run the official model-card sampling smoke test (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort="low"`).
5. Never expose `0.0.0.0` without explicit user confirmation, and never commit private paths, IPs, credentials, or patient data.

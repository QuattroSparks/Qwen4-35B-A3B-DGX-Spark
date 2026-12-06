# CLAUDE.md

Read and follow [`AGENTS.md`](AGENTS.md) in full before running any commands or making edits.

Quick summary for AI coding agents:
1. Run the preflight check (`nvidia-smi`, `nvcc`, `cmake`, `python3`, `>= 95 GB` free disk, `>= 30 GiB` free RAM).
2. Run `./build.sh` to clone & compile `jesdga95/basalt` (`8d6b695`, `sm_121`, `-DBASALT_MODELS=qwen4exp`), create `./venv`, download `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`, and pack `Qwen4-35B-A3B-RadixArk-NVFP4.basalt`.
3. Run `./start.sh` (binds `127.0.0.1:8000`, `DRAFTER=mtp --spec 8`, `--kv int8`, `--max-context 262144`). Use `DRAFTER=dflash2 ./start.sh` to switch to the embedded DFlash2 drafter. (Note: Basalt does not yet support `Looped-Qwen4-35B-A3B`, tracked in `jesdga95/basalt#1512`; an optional, untested vLLM Docker launcher is provided in `start-vllm-looped.sh`.)
4. Verify `/v1/models` shows `"loaded"` and run the official model-card sampling smoke test (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort="low"`).
5. Never expose `0.0.0.0` without explicit user confirmation, and never commit private paths, IPs, credentials, or patient data.

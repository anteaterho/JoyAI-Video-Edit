# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

JoyAI-Video-Edit: real-time, instruction-guided streaming video-to-video editing with an autoregressive diffusion model (MLLM condition encoder MiMo-VL/Qwen2.5-VL + causal video VAE "xVAE" + 16B MMDiT). Two independent halves that do **not** import from each other:

- `deploy/` — the inference server (Python package `xvideo`, run with `PYTHONPATH=deploy`) plus the in-tree CUDA op library `deploy/joyomni_ops`.
- `training/` — Stage1 AR adaptation, Stage2 Resilient-DMD distillation, LHAD long-horizon tuning, and benchmark evaluation (Python package `src`, run with `PYTHONPATH=training`). It has its own copy of the model code under `training/src/models/mmdit/`; changes to the DiT/VAE in one half are not reflected in the other.

Everything targets Linux + NVIDIA CUDA (Blackwell: B200 sm_100, RTX PRO 6000 / RTX 5090 sm_120) and bash launch scripts. It will not run on this Windows host natively; treat local work here as code editing only.

There is no lint config and no unit-test suite apart from `deploy/joyomni_ops/tests/`.

## Commands

All deploy commands run from the repo root unless noted. Full environment/weights setup is in `DEPLOYMENT.md` (SageAttention, flash-attn-4, GPTQModel and `joyomni_ops` are built/installed separately from `deploy/requirements.txt`).

```bash
# Build the required CUDA op library (needs nvcc >= 12.8 + pinned cutlass checkout dcf215af)
JOYOMNI_OPS_CUTLASS_DIR=$(pwd)/deploy/tmp/cutlass python -m pip install --no-build-isolation ./deploy/joyomni_ops
# Light build without FP8 GEMM -> must then run with JOYOMNI_FP8_IMG=0 JOYOMNI_FP8_TXT=0
JOYOMNI_OPS_NO_FP8=1 python -m pip install --no-build-isolation ./deploy/joyomni_ops

# joyomni_ops tests (plain scripts, need a GPU)
python deploy/joyomni_ops/tests/test_parity_light.py
python deploy/joyomni_ops/tests/test_bench.py --dtype bf16

# Launch server (UI at http://<host>:8080/); all config is env vars, see DEPLOYMENT.md §4
bash deploy/run_server.sh
# e.g. RTX 5090:
JOYOMNI_FA4_ATTN=0 JOYOMNI_SAGE_ATTN=1 JOYOMNI_FP8_FAST_ACCUM=1 JOYOMNI_LOW_VRAM=1 JOYOMNI_PE_BACKEND=none bash deploy/run_server.sh
```

Training/eval (run from `training/`; set `JOYAI_BASE_MODEL`, `JOYAI_VAE`, `JOYAI_TEXT_ENCODER`):

```bash
bash scripts/train/stage1_ar.sh configs/stage1_ar.py <gpus_per_node>                 # torchrun -m src.train_t2v
JOYAI_STAGE1_CKPT=... bash scripts/train/stage2_distillation.sh configs/stage2_distillation.py <gpus>   # src.train_t2v_dmd
JOYAI_STAGE2_CKPT=... bash scripts/train/stage2_distillation.sh configs/stage2_distillation_long-tuning.py <gpus>
# Benchmark generation; append --max-items 1 for a single-sample check; RUN_EVAL=True adds Gemini scoring
GPUS_PER_NODE=1 SAVE=outputs_eval/longv2vbench bash scripts/evaluation/longv2vbench.sh configs/stage2_distillation.py "$JOYAI_CHECKPOINT"
```

Configs are Python files (`training/configs/*.py`); a quick smoke test means editing `exp_name`, `max_train_steps`, `frame_buckets`, etc. there (see `training/README.md`). Stage2/LHAD checkpoints are LoRA-only — always pair them with the same `JOYAI_STAGE1_CKPT`. Eval skips existing outputs, so use a fresh `SAVE` dir when changing models/settings.

## Deploy architecture

- `deploy/run_server.sh` → `xvideo/serving/serve_joyomni_streaming.py` (FastAPI + uvicorn). It translates `JOYOMNI_*` env vars into CLI args and sets compile-cache dirs under `JOYOMNI_CACHE_ROOT` (torchinductor/triton/nv_compute — one root per GPU model). Several feature flags (`JOYOMNI_FP8_*`, `JOYOMNI_CUDA_GRAPH`, `JOYOMNI_SAGE_ATTN`, `JOYOMNI_FA4_ATTN`, `JOYOMNI_LOW_VRAM`, PE settings) are read directly from the environment inside modules, not passed as args.
- **Server layer** (`serve_joyomni_streaming.py`): routes `/`, `/health`, `/pe/enhance`, `/ws` (the main streaming WebSocket), etc. Handles a single active session (`SessionGate`), H.264 ingest/egress, recording, optional ONNX face (YuNet) / person (YOLOv8n @ fixed 320×320 via `cv2.dnn`) presence gates (missing ONNX file ⇒ gate disabled), and prompt enhancement (`pe.py` for API backend, `pe_qwen.py` for local Qwen GPTQ, or `none`).
- **Runtime layer** (`serving/joyomni_streaming.py`): `JoyOmniRuntime` owns the loaded pipeline and cached CUDA-graph runners; `JoyOmniV2VStreamingSession` runs one edit stream as a multi-threaded stage pipeline — VAE encode → DiT denoise → VAE decode → pseudo-encode (re-encode of output for history) → postprocess/JPEG — connected by queues and CUDA events. Only transformer `chunk_size=1` is supported.
- **CUDA graph** (`serving/graph_runner.py`): steady-state chunk loop is captured into a graph whose KV pool is fixed at `[sink, prev1(, ref)]` (`GRAPH_WINDOW_CHUNKS=3`); warmup/eager paths must produce exactly that window shape. Bounded KV-state + `max_temporal_ids` keeps per-chunk compute constant.
- **Models** (`xvideo/models/`): `models.py` loaders, `pipeline.py` diffusers-style `Pipeline`, `dit/dit.py` (`Transformer3DModel`, causal, local window + global sink chunk, optional ref-image cache attention for RV2V), `dit/fp8_linear.py` + `dit/sgl_fused_ops.py` wrap `joyomni_ops` kernels, `vae/` chunk-causal xVAE (+ `vae_compile.py`). Architecture defaults live in `xvideo/config.py` (`ExpConfig`).
- **Attention backend selection**: FA4 (`flash_attn.cute`, B200) → SageAttention (RTX 5090; must be built with `deploy/sageattention-cudagraph-stream.patch`, otherwise graph capture records empty graphs and outputs noise) → PyTorch SDPA/cuDNN fallback.
- `xvideo/lowvram.py`: low-VRAM mode stages the DiT to GPU block-by-block with on-the-fly FP8 quantization and CPU-offloads the text encoder.
- `deploy/static/index.html` is the browser client; `deploy/rv2v_reference/` holds reference images served to the UI.

## Local Windows + WSL2 (RTX 5090) setup

`tools/wsl_rtx5090/` holds the scripts used to run the server in WSL2 on a single RTX 5090 from this Windows checkout:
- `run_5090.sh` — launcher (5090 env flags, weights/caches under `/root/joyai`, LF copy of `deploy/run_server.sh`).
- `bench_ws.py` / `run_bench.sh` — WebSocket benchmark using `assets/input.mp4` (`file` = max throughput, `camera` = paced 24 fps) plus a per-stage summary from the server log. The server serves one session at a time, so close browser tabs first.

Gotchas found on this setup:
- The checkout uses `core.autocrlf=true`, so `.sh` files are CRLF in the worktree, and `deploy/sageattention-cudagraph-stream.patch` is CRLF even in the committed blob — strip `\r` before `git apply`.
- Measured at 480p: ~23–24 FPS steady, DiT ≈ 210–220 ms per 8-frame chunk (≈70% of chunk time); the reference image adds ~4%.
- The 5090 also drives the Windows display. Anything else using its VRAM (Chrome took ~12 GB, screen recorders) pushes Windows to page GPU memory into system RAM, and DiT/VAE then run 5–8× slower. Check this first when browser sessions run slower than the benchmark.

## Repo conventions

- `deploy/deps/` (checkpoints + compile caches), `deploy/recordings/`, `deploy/tmp/` (SageAttention/cutlass checkouts) and `deploy/hf_space/` are git-ignored; never commit them.
- Default DiT checkpoint path: `deploy/deps/checkpoints/JoyAI-Video-Edit/dit/joyai_video_edit_dit_1101_face++.pth` (override via `JOYOMNI_DIT_CKPT`).
- Don't install `ultralytics` (or anything that replaces the pinned `torch` / `opencv-python-headless`) into the deploy env.

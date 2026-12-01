#!/bin/bash
# Launch the streaming server on a RunPod RTX PRO 6000 pod prepared by setup_pod.sh.
# Default 480p @ 24 FPS with local Qwen PE. Examples:
#   bash tools/runpod/run_pod.sh
#   JOYOMNI_WIDTH=1248 JOYOMNI_HEIGHT=720 JOYOMNI_FPS=16 bash tools/runpod/run_pod.sh   # 720p
#   JOYOMNI_PE_BACKEND=none bash tools/runpod/run_pod.sh                                # no PE
# Background + log:  nohup bash tools/runpod/run_pod.sh > /workspace/logs/server.log 2>&1 &
# Open in the browser via the RunPod HTTPS proxy (needed for camera access):
#   https://<pod-id>-8080.proxy.runpod.net/
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
J="${JOYAI_HOME:-/workspace}"
CONDA_DIR="${JOYAI_CONDA_DIR:-$J/miniforge3}"

export JOYOMNI_CONDA_SH="$CONDA_DIR/etc/profile.d/conda.sh"
export JOYOMNI_CONDA_ENV="${JOYOMNI_CONDA_ENV:-joyai-video-edit}"
export JOYOMNI_CKPT_ROOT="${JOYOMNI_CKPT_ROOT:-$J/checkpoints}"
export JOYOMNI_CACHE_ROOT="${JOYOMNI_CACHE_ROOT:-$J/cache_pro6000}"
export JOYOMNI_RECORD_DIR="${JOYOMNI_RECORD_DIR:-$J/recordings}"
export HF_HOME="${HF_HOME:-$J/hf_home}"

# RTX PRO 6000: plain cuDNN SDPA (no FA4 / SageAttention), full-VRAM layout, default FP8 accumulation.
export JOYOMNI_FA4_ATTN=0 JOYOMNI_SAGE_ATTN=0 JOYOMNI_LOW_VRAM="${JOYOMNI_LOW_VRAM:-0}"
export JOYOMNI_PE_BACKEND="${JOYOMNI_PE_BACKEND:-qwen}"

mkdir -p "$JOYOMNI_RECORD_DIR" "$J/logs"
exec bash "$REPO/deploy/run_server.sh" "$@"

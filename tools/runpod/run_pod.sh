#!/bin/bash
# Launch the streaming server on a RunPod RTX 5090 / RTX PRO 6000 pod prepared by setup_pod.sh.
# GPU profile is detected from the GPU name (override: JOYAI_GPU=rtx5090|pro6000). Examples:
#   bash tools/runpod/run_pod.sh                                                        # 480p @ 24 FPS
#   JOYOMNI_WIDTH=1248 JOYOMNI_HEIGHT=720 JOYOMNI_FPS=16 bash tools/runpod/run_pod.sh   # 720p (PRO 6000 only)
#   JOYOMNI_PE_BACKEND=none bash tools/runpod/run_pod.sh                                # no PE
# Background + log:  nohup bash tools/runpod/run_pod.sh > /root/joyai/logs/server.log 2>&1 &
# Open in the browser via the RunPod HTTPS proxy (needed for camera access):
#   https://<pod-id>-8080.proxy.runpod.net/
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=gpu_profile.sh
source "$HERE/gpu_profile.sh"
J="${JOYAI_HOME:-/workspace}"      # volume: weights
L="${JOYAI_LOCAL:-/root/joyai}"    # container disk: env, caches, recordings, logs
CONDA_DIR="${JOYAI_CONDA_DIR:-/root/miniforge3}"

export JOYOMNI_CONDA_SH="$CONDA_DIR/etc/profile.d/conda.sh"
export JOYOMNI_CONDA_ENV="${JOYOMNI_CONDA_ENV:-joyai-video-edit}"
export JOYOMNI_CKPT_ROOT="${JOYOMNI_CKPT_ROOT:-$J/checkpoints}"
export JOYOMNI_CACHE_ROOT="${JOYOMNI_CACHE_ROOT:-$L/cache_$JOYAI_GPU}"
export JOYOMNI_RECORD_DIR="${JOYOMNI_RECORD_DIR:-$L/recordings}"
export HF_HOME="${HF_HOME:-$L/hf_home}"

# Fresh pod: restore the compile cache saved by save_cache.sh (skips most of the first-start compile/autotune).
CACHE_SNAP="$J/snapshots/cache_$JOYAI_GPU.tar"
if [ ! -d "$JOYOMNI_CACHE_ROOT" ] && [ -s "$CACHE_SNAP" ]; then
  echo "[run_pod] restoring compile cache $CACHE_SNAP -> $JOYOMNI_CACHE_ROOT"
  mkdir -p "$JOYOMNI_CACHE_ROOT"
  tar -C "$JOYOMNI_CACHE_ROOT" -xf "$CACHE_SNAP"
fi
export JOYOMNI_PE_BACKEND="${JOYOMNI_PE_BACKEND:-$JOYAI_DEFAULT_PE}"
export JOYOMNI_FA4_ATTN=0

case "$JOYAI_GPU" in
  # RTX 5090 (32 GB): INT8 SageAttention, bounded fp16 FP8 accumulation, low-VRAM layout.
  rtx5090) export JOYOMNI_SAGE_ATTN=1 JOYOMNI_FP8_FAST_ACCUM=1 JOYOMNI_LOW_VRAM=1 ;;
  # RTX PRO 6000 (96 GB): plain cuDNN SDPA, full-VRAM layout, default FP8 accumulation.
  pro6000) export JOYOMNI_SAGE_ATTN=0 JOYOMNI_LOW_VRAM="${JOYOMNI_LOW_VRAM:-0}" ;;
esac
echo "[run_pod] profile=$JOYAI_GPU PE=$JOYOMNI_PE_BACKEND cache=$JOYOMNI_CACHE_ROOT"

mkdir -p "$JOYOMNI_RECORD_DIR" "$L/logs"
exec bash "$REPO/deploy/run_server.sh" "$@"

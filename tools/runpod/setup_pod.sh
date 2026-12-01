#!/bin/bash
# One-time setup of a RunPod RTX PRO 6000 (sm_120) pod for the JoyAI-Video-Edit streaming server.
# Conda env, compiled kernels and weights all go on the network volume ($JOYAI_HOME, default /workspace),
# so a new pod attached to the same volume only needs run_pod.sh. Safe to re-run: finished steps are skipped.
#
# Usage (from the repo checkout on the pod):
#   bash tools/runpod/setup_pod.sh
# Options (env):
#   PE=qwen|api|none   prompt enhancement (default qwen: downloads Qwen3.6-27B INT4 + installs GPTQModel)
#   WITH_YOLO=1        also export the YOLOv8n person detector (throwaway env; default 0 = gate disabled)
#   HF_TOKEN=...       if Hugging Face downloads are rate-limited
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}" NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
J="${JOYAI_HOME:-/workspace}"
CONDA_DIR="${JOYAI_CONDA_DIR:-$J/miniforge3}"
ENV_NAME="${JOYOMNI_CONDA_ENV:-joyai-video-edit}"
CKPT="${JOYOMNI_CKPT_ROOT:-$J/checkpoints}"
CUTLASS_DIR="$J/tmp/cutlass"
PE="${PE:-qwen}"
WITH_YOLO="${WITH_YOLO:-0}"
DONE="$J/.setup_done"
export HF_HOME="${HF_HOME:-$J/hf_home}"
mkdir -p "$DONE" "$CKPT" "$J/tmp"

step() { echo; echo "===== $*"; }
done_mark() { touch "$DONE/$1"; }
is_done() { [ -f "$DONE/$1" ]; }

step "GPU check"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
if [ "$CC" != "12.0" ]; then
  echo "WARNING: compute capability $CC, expected 12.0 (RTX PRO 6000). joyomni_ops is built for sm_120a only."
fi

step "System packages"
if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates
fi

step "Miniforge ($CONDA_DIR)"
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  curl -fL -o "$J/tmp/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$J/tmp/miniforge.sh" -b -p "$CONDA_DIR"
  rm -f "$J/tmp/miniforge.sh"
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

step "Conda env $ENV_NAME"
if ! conda env list | grep -qE "^$ENV_NAME\s"; then
  conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"

if ! is_done pip_deps; then
  step "Python deps (deploy/requirements.txt)"
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install -r "$REPO/deploy/requirements.txt"
  done_mark pip_deps
fi

if ! is_done nvcc; then
  step "nvcc 12.8 + CUDA headers (conda-forge)"
  # cuda-version pins every CUDA package to 12.8 so the headers match nvcc and torch cu128.
  conda install -y -c conda-forge cuda-version=12.8 cuda-nvcc cuda-cudart-dev \
    libcublas-dev libcusparse-dev libcusolver-dev
  done_mark nvcc
fi
nvcc --version | grep release

if [ "$PE" = "qwen" ] && ! is_done gptqmodel; then
  step "GPTQModel wheel (sm120, for local Qwen PE)"
  python -m pip install --index-url https://pypi.org/simple/ \
    'https://github.com/ModelCloud/GPTQModel/releases/download/v6.0.3/gptqmodel-6.0.3%2Bcu128torch2.9-cp310-cp310-linux_x86_64.whl'
  done_mark gptqmodel
fi

if ! is_done joyomni_ops; then
  step "joyomni_ops (FP8 GEMM, sm_120a)"
  if [ ! -d "$CUTLASS_DIR/.git" ]; then
    git clone https://github.com/NVIDIA/cutlass.git "$CUTLASS_DIR"
  fi
  git -C "$CUTLASS_DIR" checkout -q dcf215af
  CUDA_HOME="$CONDA_PREFIX" JOYOMNI_OPS_CUDA_ARCHS=120a JOYOMNI_OPS_CUTLASS_DIR="$CUTLASS_DIR" \
    MAX_JOBS="${MAX_JOBS:-$(nproc)}" \
    python -m pip install --no-build-isolation "$REPO/deploy/joyomni_ops"
  done_mark joyomni_ops
fi

step "Weights -> $CKPT (hf download skips files already present)"
hf download jdopensource/JoyAI-Video-Edit --repo-type model \
  --local-dir "$CKPT/JoyAI-Video-Edit" \
  --include "dit/joyai_video_edit_dit_1101_face++.pth" "vae/*"
hf download XiaomiMiMo/MiMo-VL-7B-RL-2508 --repo-type model \
  --local-dir "$CKPT/MiMo-VL-7B-RL-2508"
if [ "$PE" = "qwen" ]; then
  hf download btbtyler09/Qwen3.6-27B-GPTQ-4bit \
    --revision bcfe8a7ec20eec6ce67ded4669819ae77e73af3a \
    --local-dir "$CKPT/Qwen3.6-27B-GPTQ-Int4-FOEM"
fi

step "YuNet face detector"
if [ ! -s "$CKPT/face_detection_yunet_2023mar.onnx" ]; then
  curl -fL -o "$CKPT/face_detection_yunet_2023mar.onnx" \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
fi

if [ "$WITH_YOLO" = "1" ] && [ ! -s "$CKPT/yolov8n.onnx" ]; then
  step "YOLOv8n person detector (exported in a throwaway env, never the deploy env)"
  conda deactivate
  conda create -y -n yolo-export python=3.10
  conda activate yolo-export
  pip install --index-url https://pypi.org/simple/ \
    --extra-index-url https://download.pytorch.org/whl/cpu ultralytics onnx onnxslim
  pip uninstall -y opencv-python
  pip install --index-url https://pypi.org/simple/ opencv-python-headless
  (cd "$J/tmp" && python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=320, opset=12)" \
     && mv yolov8n.onnx "$CKPT/" && rm -f yolov8n.pt)
  conda deactivate
  conda env remove -y -n yolo-export
  conda activate "$ENV_NAME"
fi

step "Verify imports"
python - <<'PY'
import torch, cv2, av, transformers, diffusers
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| avail", torch.cuda.is_available(),
      "| cc", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
import joyomni_ops; print("joyomni_ops: OK | has_fp8 =", joyomni_ops.has_fp8())
try:
    import gptqmodel; print("gptqmodel: OK", gptqmodel.__version__)
except Exception as e:
    print("gptqmodel: absent (fine unless JOYOMNI_PE_BACKEND=qwen) ->", e)
PY
df -h "$J" | tail -1
echo
echo "Setup done. Start the server with: bash $REPO/tools/runpod/run_pod.sh"

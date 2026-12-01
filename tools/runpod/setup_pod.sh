#!/bin/bash
# Setup of a RunPod RTX 5090 or RTX PRO 6000 (both sm_120) pod for the JoyAI-Video-Edit streaming server.
#
# Storage layout (RunPod Global volumes do not support chmod/symlinks, so no conda env or git repo there):
#   container disk  $JOYAI_LOCAL (/root/joyai) + $JOYAI_CONDA_DIR (/root/miniforge3): repo, conda env, builds,
#                   compile caches, logs. Erased when the pod stops.
#   volume          $JOYAI_HOME (/workspace): weights + a tar snapshot of the built conda env. Persistent.
# The first run builds everything (~30+ min) and saves the env snapshot; on a new pod the snapshot is
# restored in a few minutes instead of rebuilding. Safe to re-run: finished steps are skipped.
#
# Usage (repo cloned onto the container disk):
#   git clone -b local/wsl-rtx5090 https://github.com/anteaterho/JoyAI-Video-Edit.git /root/joyai/JoyAI-Video-Edit
#   bash /root/joyai/JoyAI-Video-Edit/tools/runpod/setup_pod.sh
# Options (env):
#   JOYAI_GPU=rtx5090|pro6000  GPU profile (default: detected from the GPU name)
#   PE=qwen|api|none   prompt enhancement (default: none on rtx5090, qwen on pro6000;
#                      qwen downloads Qwen3.6-27B INT4 + installs GPTQModel)
#   WITH_YOLO=1        also export the YOLOv8n person detector (throwaway env; default 0 = gate disabled)
#   HF_TOKEN=...       if Hugging Face downloads are rate-limited
#   MAX_JOBS=N         parallel CUDA compile jobs (default 8; nproc in a container can report all host cores -> OOM)
#   SAGE_MAX_JOBS, SAGE_EXT_PARALLEL, SAGE_NVCC_THREADS  SageAttention build parallelism (default 4, 1, 4)
#   NO_SNAPSHOT=1      skip restoring / saving the conda env snapshot
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}" NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=gpu_profile.sh
source "$HERE/gpu_profile.sh"
J="${JOYAI_HOME:-/workspace}"
L="${JOYAI_LOCAL:-/root/joyai}"
CONDA_DIR="${JOYAI_CONDA_DIR:-/root/miniforge3}"
ENV_NAME="${JOYOMNI_CONDA_ENV:-joyai-video-edit}"
CKPT="${JOYOMNI_CKPT_ROOT:-$J/checkpoints}"
SNAPSHOT="$J/snapshots/miniforge3-$JOYAI_GPU.tar"
CUTLASS_DIR="$L/tmp/cutlass"
SAGE_DIR="$L/tmp/SageAttention"
PE="${PE:-$JOYAI_DEFAULT_PE}"
WITH_YOLO="${WITH_YOLO:-0}"
DONE="$CONDA_DIR/.setup_done"     # travels with the env snapshot
CHANGED=0
export HF_HOME="${HF_HOME:-$L/hf_home}"
mkdir -p "$CKPT" "$L/tmp" "$(dirname "$SNAPSHOT")"

step() { echo; echo "===== $* ($(date +%T))"; }
done_mark() { mkdir -p "$DONE"; touch "$DONE/$1"; CHANGED=1; }
is_done() { [ -f "$DONE/$1" ]; }

step "GPU check (profile: $JOYAI_GPU, PE: $PE)"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
if [ "$CC" != "12.0" ]; then
  echo "WARNING: compute capability $CC, expected 12.0. joyomni_ops / SageAttention are built for sm_120 only."
fi
df -h / "$J" | sed 1d

step "System packages"
if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates
fi

if [ ! -x "$CONDA_DIR/bin/conda" ] && [ -s "$SNAPSHOT" ] && [ "${NO_SNAPSHOT:-0}" != "1" ]; then
  step "Restore conda env snapshot $SNAPSHOT -> $CONDA_DIR"
  tar -C "$(dirname "$CONDA_DIR")" -xf "$SNAPSHOT"
fi

step "Miniforge ($CONDA_DIR)"
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  curl -fL -o "$L/tmp/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$L/tmp/miniforge.sh" -b -p "$CONDA_DIR"
  rm -f "$L/tmp/miniforge.sh"
  CHANGED=1
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

step "Conda env $ENV_NAME"
if ! conda env list | grep -qE "^$ENV_NAME\s"; then
  conda create -y -n "$ENV_NAME" python=3.10
  CHANGED=1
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
    MAX_JOBS="${MAX_JOBS:-8}" \
    python -m pip install --no-build-isolation "$REPO/deploy/joyomni_ops"
  done_mark joyomni_ops
fi

if [ "$JOYAI_GPU" = "rtx5090" ] && ! is_done sageattention; then
  step "SageAttention 2.2.0 + CUDA-graph stream patch (RTX 5090)"
  if [ ! -d "$SAGE_DIR/.git" ]; then
    git clone https://github.com/thu-ml/SageAttention.git "$SAGE_DIR"
  fi
  git -C "$SAGE_DIR" checkout -q -f d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5
  # The committed patch blob is CRLF: strip \r before applying. Without the patch, graph capture
  # records empty graphs and the server outputs noise.
  tr -d '\r' < "$REPO/deploy/sageattention-cudagraph-stream.patch" | git -C "$SAGE_DIR" apply -
  # EXT_PARALLEL>1 builds the extensions concurrently, but torch's cpp_extension writes one shared
  # build/temp*/build.ninja for all of them: the builds race, some objects are silently never compiled, and
  # the link fails with "cannot find ...sm80/sm89...o" and no compile error. Build extensions one at a time.
  rm -rf "$SAGE_DIR/build"
  (cd "$SAGE_DIR" && CUDA_HOME="$CONDA_PREFIX" TORCH_CUDA_ARCH_LIST=12.0 \
     EXT_PARALLEL="${SAGE_EXT_PARALLEL:-1}" NVCC_APPEND_FLAGS="--threads ${SAGE_NVCC_THREADS:-4}" \
     MAX_JOBS="${SAGE_MAX_JOBS:-4}" \
     python setup.py install)
  done_mark sageattention
fi

step "Weights -> $CKPT (hf download skips files already present)"
hf download jdopensource/JoyAI-Video-Edit --repo-type model \
  --local-dir "$CKPT/JoyAI-Video-Edit" \
  --include "dit/joyai_video_edit_dit_1101_face++.pth" --include "vae/*"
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
  (cd "$L/tmp" && python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=320, opset=12)" \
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
for mod in ("sageattention", "gptqmodel"):
    try:
        __import__(mod); print(f"{mod}: OK")
    except Exception as e:
        print(f"{mod}: absent ->", e)
PY

if [ "${NO_SNAPSHOT:-0}" != "1" ] && { [ "$CHANGED" = "1" ] || [ ! -s "$SNAPSHOT" ]; }; then
  step "Save conda env snapshot -> $SNAPSHOT"
  conda clean -afy >/dev/null
  python -m pip cache purge >/dev/null 2>&1 || true
  tar -C "$(dirname "$CONDA_DIR")" -cf "$L/tmp/snapshot.tar" "$(basename "$CONDA_DIR")"
  cp "$L/tmp/snapshot.tar" "$SNAPSHOT.tmp" && mv -f "$SNAPSHOT.tmp" "$SNAPSHOT"
  rm -f "$L/tmp/snapshot.tar"
  ls -lh "$SNAPSHOT"
fi

df -h / "$J" | sed 1d
echo
echo "Setup done ($JOYAI_GPU). Start the server with: bash $REPO/tools/runpod/run_pod.sh"

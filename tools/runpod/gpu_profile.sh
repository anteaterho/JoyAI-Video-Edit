# Sourced by setup_pod.sh / run_pod.sh. Sets JOYAI_GPU (rtx5090|pro6000) and JOYAI_DEFAULT_PE.
# Both cards are sm_120, so the profile is picked from the GPU name; override with JOYAI_GPU=...
if [ -z "${JOYAI_GPU:-}" ]; then
  _gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  case "$_gpu_name" in
    *5090*)       JOYAI_GPU=rtx5090 ;;
    *"PRO 6000"*) JOYAI_GPU=pro6000 ;;
    *) echo "Unsupported GPU '$_gpu_name'; set JOYAI_GPU=rtx5090|pro6000 to force a profile." >&2; exit 1 ;;
  esac
fi
case "$JOYAI_GPU" in
  rtx5090) JOYAI_DEFAULT_PE=none ;;   # 32 GB: no room for the local Qwen PE next to the video model
  pro6000) JOYAI_DEFAULT_PE=qwen ;;
  *) echo "Unknown JOYAI_GPU='$JOYAI_GPU' (expected rtx5090|pro6000)" >&2; exit 1 ;;
esac
export JOYAI_GPU JOYAI_DEFAULT_PE

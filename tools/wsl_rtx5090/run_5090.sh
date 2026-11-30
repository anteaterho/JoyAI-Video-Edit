#!/bin/bash
# RTX 5090 (32 GB) launcher for running the streaming server inside WSL2.
# Repo code stays on the Windows drive; weights/caches live on the WSL ext4 disk ($JOYAI_HOME).
# Usage (from Windows):  wsl -d Ubuntu-24.04 -u root -- bash -c '/path/to/run_5090.sh > /root/joyai/server.log 2>&1'
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
J="${JOYAI_HOME:-/root/joyai}"
mkdir -p "$J/recordings"
# A Windows checkout with core.autocrlf=true has CRLF scripts -> run an LF copy pinned to the repo's deploy dir.
tr -d '\r' < "$REPO/deploy/run_server.sh" \
  | sed "s#^HERE=.*#HERE=\"$REPO/deploy\"#" > "$J/run_server_lf.sh"
export JOYOMNI_CONDA_SH="${JOYOMNI_CONDA_SH:-/root/miniforge3/etc/profile.d/conda.sh}"
export JOYOMNI_CONDA_ENV="${JOYOMNI_CONDA_ENV:-joyai-video-edit}"
export JOYOMNI_CKPT_ROOT="${JOYOMNI_CKPT_ROOT:-$J/checkpoints}"
export JOYOMNI_CACHE_ROOT="${JOYOMNI_CACHE_ROOT:-$J/cache_rtx5090}"
export JOYOMNI_RECORD_DIR="${JOYOMNI_RECORD_DIR:-$J/recordings}"
export JOYOMNI_FA4_ATTN=0 JOYOMNI_SAGE_ATTN=1 JOYOMNI_FP8_FAST_ACCUM=1 JOYOMNI_LOW_VRAM=1
export JOYOMNI_PE_BACKEND="${JOYOMNI_PE_BACKEND:-none}"
exec bash "$J/run_server_lf.sh" "$@"

#!/bin/bash
# Save the torch.compile / Triton / CUDA JIT caches of a warmed-up server to the volume. On the next pod,
# run_pod.sh restores them before launching, so the first start skips most of the compile + autotune.
# Run it after the server printed "Application startup complete" (ideally after one real streaming session).
#   bash tools/runpod/save_cache.sh
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=gpu_profile.sh
source "$HERE/gpu_profile.sh"
J="${JOYAI_HOME:-/workspace}"
L="${JOYAI_LOCAL:-/root/joyai}"
CACHE="${JOYOMNI_CACHE_ROOT:-$L/cache_$JOYAI_GPU}"
SNAP="$J/snapshots/cache_$JOYAI_GPU.tar"

[ -d "$CACHE" ] || { echo "No compile cache at $CACHE (start the server once first)." >&2; exit 1; }
mkdir -p "$(dirname "$SNAP")" "$L/tmp"
du -sh "$CACHE"
# Build the tar on the container disk, then copy it to the volume in one go (the volume is S3-backed).
tar -C "$CACHE" -cf "$L/tmp/cache.tar" .
cp "$L/tmp/cache.tar" "$SNAP.tmp" && mv -f "$SNAP.tmp" "$SNAP"
rm -f "$L/tmp/cache.tar"
ls -lh "$SNAP"

#!/bin/bash
# Benchmark a running server with assets/input.mp4 and summarize the per-stage server profile.
# Usage: run_bench.sh file|camera [...]   (extra client args via BENCH_EXTRA, e.g. BENCH_EXTRA="--ref img.png")
# Requires that no browser session currently holds the (single) GPU session.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}" NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source "${JOYOMNI_CONDA_SH:-/root/miniforge3/etc/profile.d/conda.sh}"; conda activate "${JOYOMNI_CONDA_ENV:-joyai-video-edit}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VID="$HERE/../../assets/input.mp4"
LOG="${JOYAI_SERVER_LOG:-/root/joyai/server.log}"
for mode in "$@"; do
  L=$(wc -l < "$LOG")
  echo "===== MODE $mode"
  timeout 600 python "$HERE/bench_ws.py" "$VID" --mode "$mode" --frames 400 $BENCH_EXTRA
  echo "----- server profile (steady chunks, skipping first 5)"
  tail -n +$((L+1)) "$LOG" | grep -E "^#####\[STREAM\] chunk=" | awk 'NR>5' > "/tmp/prof_$mode.txt"
  python - "/tmp/prof_$mode.txt" <<'PY'
import re, sys, statistics as st
rows = [{k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)s', l)} for l in open(sys.argv[1])]
rows = [r for r in rows if r]
print("steady chunks:", len(rows))
for k in ["elapsed", "vae_enc", "dit", "kv_store", "vae_dec", "jpeg"]:
    v = [r[k] for r in rows if k in r]
    if v:
        print(f"{k:9s} mean={st.mean(v)*1000:7.1f}ms  median={st.median(v)*1000:7.1f}ms  max={max(v)*1000:7.1f}ms")
PY
  tail -n +$((L+1)) "$LOG" | grep -E "STREAM-QWAIT" | tail -3
  sleep 3
done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader

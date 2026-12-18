#!/usr/bin/env bash
# Live demo for the presentation: SuperADD inference on GPU 1 (~33 s on RTX 4090), then the figures in eog.
# Usage: scripts/run_demo.sh            (GPU=0 scripts/run_demo.sh to use another GPU)
# If it fails, use scripts/run_demo_saved.sh (saved maps, ~2 s).
set -uo pipefail
source "$(dirname "$0")/demo_env.sh"
GPU=${GPU:-1}

# warn if another process is using the GPU (the demo needs ~12 GB)
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU" 2>/dev/null)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null)
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -F "$uuid")
if [ -z "$uuid" ]; then
  echo "경고: GPU $GPU를 찾지 못했습니다. 실패하면 scripts/run_demo_saved.sh를 쓰세요."
elif [ -n "$apps" ] || [ "${used:-0}" -gt 1000 ]; then
  echo "경고: GPU $GPU에서 다른 작업이 실행 중입니다 (${used} MiB 사용). 느려지거나 메모리가 부족할 수 있습니다."
  echo "$apps"
else
  echo "GPU $GPU 비어 있음 (${used} MiB 사용)"
fi

rm -rf "$OUT"
CUDA_VISIBLE_DEVICES=$GPU python scripts/demo.py --live --out "$OUT" 2>&1 | grep --line-buffered -v '^Using cache found'
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "라이브 실행 실패: scripts/run_demo_saved.sh를 쓰세요"; exit 1; }
show_figures

#!/usr/bin/env bash
# Overnight run (2 GPUs). Phases:
#   1. C-2 fitting inference with the baseline memory banks (validation + synthetic), both GPUs;
#      C-2 train reference statistics on CPU in parallel.
#   2. GPU0: retrain global-brightness control -> test_public split maps
#      GPU1: retrain A v1 (spotlight augmentation) -> test_public split maps
#      (walnuts, the RAM-heaviest category, is first on GPU0 and last on GPU1 so they never overlap)
#   3. C-2 fitting inference with the A v1 memory banks (for A+C), both GPUs.
# Markers: superadd/outputs/overnight/phase{1,2,3}.done ; logs: superadd/outputs/overnight/*.log
# Usage: nohup scripts/overnight.sh > superadd/outputs/overnight/driver.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-/home/cvlab/anaconda3/envs/MVTecAD2/bin/python}
export PYTHONPATH="$ROOT/superadd/utils:$ROOT/superadd/tracks/industrial/src:$ROOT"
OUT="$ROOT/superadd/outputs"
LOG="$OUT/overnight"
mkdir -p "$LOG"
cd "$ROOT"
stamp() { echo "[$(date '+%F %T')] $*"; }

BASE_CFG="$ROOT/configs/superadd_test_public_withgood.json"
GLOB_CFG="$ROOT/configs/superadd_globalaug.json"
SPOT_CFG="$ROOT/configs/superadd_spotlightaug.json"
HALF_A="walnuts fabric rice sheet_metal"
HALF_B="can fruit_jelly vial wallplugs"

# ---------------- phase 1
if [ ! -f "$LOG/phase1.done" ]; then
  stamp "phase 1: C-2 fit inference (baseline) + reference"
  $PY scripts/c2_reference.py --data superadd/data/mvtec_ad_2 --out "$OUT/c2/reference" > "$LOG/c2_reference.log" 2>&1 &
  P0=$!
  SUPERADD_CONFIG=$BASE_CFG CUDA_VISIBLE_DEVICES=0 $PY scripts/c2_fit_inference.py --out "$OUT/c2/fit/baseline" $HALF_A > "$LOG/fit_baseline_gpu0.log" 2>&1 &
  P1=$!
  SUPERADD_CONFIG=$BASE_CFG CUDA_VISIBLE_DEVICES=1 $PY scripts/c2_fit_inference.py --out "$OUT/c2/fit/baseline" $HALF_B > "$LOG/fit_baseline_gpu1.log" 2>&1 &
  P2=$!
  wait $P0 $P1 $P2
  touch "$LOG/phase1.done"; stamp "phase 1 done"
fi

# ---------------- phase 2
if [ ! -f "$LOG/phase2.done" ]; then
  stamp "phase 2: retrain global control (GPU0) and A v1 (GPU1), then test_public maps"
  (cd superadd && SUPERADD_CONFIG=$GLOB_CFG CUDA_VISIBLE_DEVICES=0 $PY -m industrial.train > "$LOG/train_globalaug.log" 2>&1 \
     && cd "$ROOT" && SUPERADD_CONFIG=$GLOB_CFG CUDA_VISIBLE_DEVICES=0 $PY scripts/extract_superadd.py --out "$OUT/maps_globalaug" > "$LOG/extract_globalaug.log" 2>&1) &
  P1=$!
  (cd superadd && SUPERADD_CONFIG=$SPOT_CFG CUDA_VISIBLE_DEVICES=1 $PY -m industrial.train > "$LOG/train_spotlightaug.log" 2>&1 \
     && cd "$ROOT" && SUPERADD_CONFIG=$SPOT_CFG CUDA_VISIBLE_DEVICES=1 $PY scripts/extract_superadd.py --out "$OUT/maps_spotlightaug" > "$LOG/extract_spotlightaug.log" 2>&1) &
  P2=$!
  wait $P1 $P2
  touch "$LOG/phase2.done"; stamp "phase 2 done"
fi

# ---------------- phase 3
if [ ! -f "$LOG/phase3.done" ]; then
  stamp "phase 3: C-2 fit inference with A v1 memory banks"
  SUPERADD_CONFIG=$SPOT_CFG CUDA_VISIBLE_DEVICES=0 $PY scripts/c2_fit_inference.py --out "$OUT/c2/fit/spotlightaug" $HALF_A > "$LOG/fit_spotlightaug_gpu0.log" 2>&1 &
  P1=$!
  SUPERADD_CONFIG=$SPOT_CFG CUDA_VISIBLE_DEVICES=1 $PY scripts/c2_fit_inference.py --out "$OUT/c2/fit/spotlightaug" $HALF_B > "$LOG/fit_spotlightaug_gpu1.log" 2>&1 &
  P2=$!
  wait $P1 $P2
  touch "$LOG/phase3.done"; stamp "phase 3 done"
fi
stamp "all done"

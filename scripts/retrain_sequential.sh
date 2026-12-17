#!/usr/bin/env bash
# Sequential rerun of phase 2 (overnight.sh trained two models in parallel and was OOM-killed).
# One category at a time, one process at a time: train -> test_public maps -> per-category evaluation.
#   1. A v1 (spotlight augmentation): the 6 categories missing after the OOM
#   2. global-brightness control: all 8 categories
# After each method is complete: scores, pixel counts, eval.compare, eval.verdict.
# train.py reseeds numpy for every category, so separate processes follow the same per-category procedure.
# Finished steps leave a marker (<log dir>/*.done) and are skipped on restart.
# A failed category is logged and the run goes on; the full comparison then is skipped.
# Usage: systemd-run --user --unit=spotlight-retrain scripts/retrain_sequential.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-/home/cvlab/anaconda3/envs/MVTecAD2/bin/python}
export PYTHONPATH="$ROOT/superadd/utils:$ROOT/superadd/tracks/industrial/src:$ROOT"
export CUDA_VISIBLE_DEVICES=${GPU:-1} PYTHONUNBUFFERED=1
OUT="$ROOT/superadd/outputs"; LOG="$OUT/retrain"
mkdir -p "$LOG/configs"
exec 9> "$LOG/lock"; flock -n 9 || { echo "already running"; exit 1; }
exec >> "$LOG/driver.log" 2>&1
stamp() { echo "[$(date '+%F %T')] $*"; }
FAILED=0
# RAM needed per training (GB): estimated peak of train images + prototype embeddings + one layer copy, plus ~5
declare -A RAM=([sheet_metal]=35 [vial]=42 [wallplugs]=74 [rice]=78 [fabric]=95 [walnuts]=106 [can]=49 [fruit_jelly]=45)

step() {  # step <name> <min free RAM in GB> <command...>
  local name=$1 need=$2; shift 2
  [ -f "$LOG/$name.done" ] && { stamp "skip  $name (done)"; return 0; }
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "$need" ]; do
    stamp "wait  $name: less than ${need} GB RAM available"; sleep 60
  done
  stamp "start $name"
  if "$@" > "$LOG/$name.log" 2>&1; then touch "$LOG/$name.done"; stamp "done  $name"
  else stamp "FAIL  $name (exit $?)"; FAILED=1; return 1; fi
}
train() { (cd "$ROOT/superadd" && SUPERADD_CONFIG=$1 "$PY" -m industrial.train); }
extract() { (cd "$ROOT" && SUPERADD_CONFIG=$1 "$PY" scripts/extract_superadd.py --out "$2" "$3"); }

category() {  # category <method> <category> : train, maps, evaluation
  local m=$1 c=$2 cfg="$LOG/configs/$1_$2.json"
  "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); d['categories']=[sys.argv[2]]; json.dump(d,open(sys.argv[3],'w'),indent=4)" \
    "$ROOT/configs/superadd_$m.json" "$c" "$cfg"
  step "${m}_${c}_1train" "${RAM[$c]}" train "$cfg" &&
  step "${m}_${c}_2maps" 20 extract "$cfg" "$OUT/maps_$m" "$c" &&
  step "${m}_${c}_3eval" 20 "$PY" -m eval.retrain_category --method "$m" --maps "$OUT/maps_$m" --category "$c"
}
full() {  # full <method> <label> : all-category tables
  local m=$1
  step "${m}_all_scores" 20 "$PY" -m eval.image_scores "$OUT/maps_$m" "results/${m}_image_scores.csv" &&
  step "${m}_all_counts" 20 env SUPERADD_CONFIG="$ROOT/configs/superadd_$m.json" "$PY" -m eval.pixel_counts "$OUT/maps_$m" "results/${m}_pixel_counts.csv" &&
  step "${m}_all_compare" 20 "$PY" -m eval.compare --name "$m" --label "$2" --method-scores "results/${m}_image_scores.csv" --method-counts "results/${m}_pixel_counts.csv" &&
  step "${m}_all_verdict" 20 "$PY" -m eval.verdict
}

cd "$ROOT"
stamp "=== retrain started (pid $$, GPU $CUDA_VISIBLE_DEVICES)"
for c in sheet_metal vial wallplugs rice fabric walnuts; do category spotlightaug "$c"; done
for c in can fruit_jelly; do step "spotlightaug_${c}_3eval" 20 "$PY" -m eval.retrain_category --method spotlightaug --maps "$OUT/maps_spotlightaug" --category "$c"; done
[ $FAILED = 0 ] && full spotlightaug "A v1: 스포트라이트 증강"
A_OK=$((1 - FAILED)); FAILED=0
for c in sheet_metal vial wallplugs rice fabric walnuts can fruit_jelly; do category globalaug "$c"; done
[ $FAILED = 0 ] && full globalaug "대조군 2: 전역 밝기 증강 (예산 일치)"
if [ $A_OK = 1 ] && [ $FAILED = 0 ]; then
  step paired_compare 20 "$PY" -m eval.compare --name spotlightaug_vs_globalaug --label "A v1 (기준 = 전역 밝기 대조군)" \
    --base-scores results/globalaug_image_scores.csv --base-counts results/globalaug_pixel_counts.csv \
    --method-scores results/spotlightaug_image_scores.csv --method-counts results/spotlightaug_pixel_counts.csv &&
  step paired_verdict 20 "$PY" -m eval.verdict
fi
stamp "=== retrain finished (A v1 ok=$A_OK, control ok=$((1 - FAILED)))"

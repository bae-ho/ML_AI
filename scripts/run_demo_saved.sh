#!/usr/bin/env bash
# Fallback demo: the same figures from saved anomaly maps (no model, no GPU, ~2 s), then eog.
# Usage: scripts/run_demo_saved.sh      (MAPS=<dir> to use another map folder)
set -uo pipefail
source "$(dirname "$0")/demo_env.sh"
MAPS=${MAPS:-$REPO/../analysis_lighting/maps/superadd}
rm -rf "$OUT"
python scripts/demo.py --maps "$MAPS" --out "$OUT" || exit 1
show_figures

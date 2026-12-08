#!/usr/bin/env bash
# Evaluate on test_public. Prints per-category AUROC_0.05 / SegF1 and writes
# superadd/outputs/<badonly|withgood>/scores_test_public.csv.
# Usage: scripts/test.sh [config]
#   configs/superadd_test_public_badonly.json  -> paper setting (83.93 / 62.61)
#   configs/superadd_test_public_withgood.json -> good images included (84.53 / 60.71)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export SUPERADD_CONFIG="$(realpath "${1:-$ROOT/configs/superadd_test_public_badonly.json}")"
echo "config: $SUPERADD_CONFIG"
cd "$ROOT/superadd"
test-industrial

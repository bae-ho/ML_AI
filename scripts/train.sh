#!/usr/bin/env bash
# Build the SuperADD memory banks for all 8 categories (writes superadd/models/<category>.npz, ~2 GB each).
# Usage: scripts/train.sh [config]   (run inside the activated conda env; pick a GPU with CUDA_VISIBLE_DEVICES)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export SUPERADD_CONFIG="$(realpath "${1:-$ROOT/configs/superadd_test_public_badonly.json}")"
echo "config: $SUPERADD_CONFIG"
cd "$ROOT/superadd"
train-industrial

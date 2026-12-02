#!/usr/bin/env bash
set -euo pipefail

submission_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$submission_root"

for seed in 0 1 2 3 4; do
  uv run python experiments/train_dppin.py --config-name dppin_node train.seed="$seed"
  uv run python experiments/train_dppin.py --config-name dppin_edge train.seed="$seed"
done

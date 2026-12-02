#!/usr/bin/env bash
set -euo pipefail

submission_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$submission_root"

for seed in 0 1 2 3 4; do
  for target in degree triangle clustering two_hop core; do
    for family in er sbm ba; do
      uv run python experiments/train_synthetic.py dataset.target="$target" dataset.graph_family="$family" dataset.seed="$seed" train.seed="$seed"
    done
  done

  for target in degree two_hop; do
    for model in holoadit advdifformer; do
      uv run python experiments/train_feature_shift.py experiment=single_environment dataset.target="$target" model.name="$model" dataset.seed="$seed" train.seed="$seed"
      uv run python experiments/train_feature_shift.py experiment=multi_environment dataset.target="$target" model.name="$model" 'dataset.train_correlations=[0.9,0.7,0.5]' dataset.seed="$seed" train.seed="$seed"
    done
  done
done

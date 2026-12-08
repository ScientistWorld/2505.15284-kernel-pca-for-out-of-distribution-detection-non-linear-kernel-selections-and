#!/bin/bash
# Run the baselines (energy, MSP, linear PCA) and export them to outputs/<name>/detector/,
# then score everything on the visible validation set.
# KNN with the full training bank is available via `--methods knn`, but its state is the whole
# training bank (storage ratio 1.0 > cap 0.5), so the evaluators record it as failed.
set -euo pipefail
cd /home/user
bash scripts/build_features.sh
python -m baseline.run_baselines "$@"
bash scripts/evaluate.sh

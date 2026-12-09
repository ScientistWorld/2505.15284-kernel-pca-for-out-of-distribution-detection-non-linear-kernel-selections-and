#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet; CPU is enough).
# Reproduces the reference end to end: fit-set features from the frozen released backbone,
# the paper's Cosine-Gaussian KPCA (RFF, gamma=2, M=2048, 80% explained variance, seed 0) and the
# shipped baselines, then scores every detector on the visible set (scoring/scores.json,
# scoring/scores_train.json) and the hidden test (scoring/scores_test.json).
# The red-team / hardening checks are not part of this script: see redteam/hardening/run_checks.sh.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
N=$(nproc); export OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "fit-set features"
bash scripts/build_features.sh
step "visible / hidden splits (committed; rebuilt only if missing)"
if [ ! -f data/val_features.npz ] || [ ! -f eval/test/hidden_features.npz ]; then
  python eval/test/build_splits.py
fi
step "reference method + baselines"
rm -rf outputs && mkdir -p outputs
bash scripts/method.sh
bash scripts/baseline.sh
step "evaluators"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cat scoring/scores_test.json
step "validate"
python validate.py --post-design
step "done"

#!/bin/bash
# Reproduce the reference end to end inside the container (CPU is enough).
# Assumes scripts/download.sh has been run. Writes outputs/{kpca_rff,energy,msp,pca}/ and
# scoring/scores.json + scoring/scores_train.json (visible validation set). The hidden test
# (scripts/evaluate_test.sh) is run separately by the gym.
set -euo pipefail
cd /home/user
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh

#!/bin/bash
# Reproduce the reference end to end inside the container (CPU is enough).
# Assumes scripts/download.sh has been run. Builds the fit-set features (scripts/method.sh does
# it if missing), writes outputs/{kpca_rff,energy,msp,pca}/ and scores them on the visible
# validation set (scoring/scores.json, scoring/scores_train.json). The hidden test
# (scripts/evaluate_test.sh) is run separately by the gym.
set -euo pipefail
cd /home/user
bash scripts/build_features.sh
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh

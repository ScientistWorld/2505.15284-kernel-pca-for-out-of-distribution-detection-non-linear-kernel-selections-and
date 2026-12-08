#!/bin/bash
# Visible (train-side) evaluation: every method under outputs/*/detector/ on data/val_features.npz.
# Writes scoring/scores_train.json and scoring/scores_train_details.json. No arguments needed.
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --scores-out scoring/scores_train.json --details-out scoring/scores_train_details.json

#!/bin/bash
# Score every method under outputs/*/detector/ on the visible validation set
# (data/val_features.npz) and write scoring/scores.json. Uses only code in eval/.
#
# A method is a folder outputs/<name>/detector/ containing detector.py with
#   load(state_dir) -> object with .score(features[N,512] float32, logits[N,10] float32) -> scores[N]
# (higher = more in-distribution) plus whatever state files it needs. See briefing/evaluation.md.
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --scores-out scoring/scores.json --details-out scoring/scores_details.json

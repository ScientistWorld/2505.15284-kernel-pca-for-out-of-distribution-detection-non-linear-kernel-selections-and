#!/bin/bash
# Hidden test: every method under outputs/*/detector/ on eval/test/hidden_features.npz.
# Writes scoring/scores_test.json (ranked) and scoring/scores_test_details.json. No arguments.
# Any pre-existing scores_test.json is removed first, so only this run's numbers can be read.
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json scoring/scores_test_details.json
python eval/test/evaluate.py --scores-out scoring/scores_test.json --details-out scoring/scores_test_details.json

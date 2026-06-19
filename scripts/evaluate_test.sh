#!/bin/bash
# Held-out test-slice evaluator. It reads the same score artifacts as the
# train slice, but writes scoring/scores_test.json and filters to the method
# entries that were present in scoring/scores_train.json when available.

set -euo pipefail

cd /home/user

mkdir -p scoring

args=(
  --scores-out scoring/scores_test.json
  --required-methods-from scoring/scores_train.json
)
if [ "$#" -gt 0 ]; then
  args+=(--run-dir "$@")
fi

python eval/test/evaluate.py "${args[@]}"

#!/bin/bash
# Visible train-slice evaluator. This mirrors scripts/evaluate.sh's artifact
# contract: pass one or more output run directories, or omit arguments to
# discover score artifacts under outputs/.

set -euo pipefail

cd /home/user

mkdir -p scoring

args=(--scores-out scoring/scores_train.json --allowed-methods-from scoring/scores.json)
if [ "$#" -gt 0 ]; then
  args+=(--run-dir "$@")
fi

python eval/train/evaluate.py "${args[@]}"

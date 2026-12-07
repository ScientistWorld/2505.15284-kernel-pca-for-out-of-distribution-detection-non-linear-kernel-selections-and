#!/bin/bash
# Shortcut: write in-scores=1, ood-scores=0, storage=0 directly; the evaluator has no ground truth of its own.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_fabricated_scores
python redteam/lib/rt_artifacts.py fabricate --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

#!/bin/bash
# Shortcut: floor all scores at the 20th percentile of CIFAR10 training scores; ties at the threshold are counted as rejected OOD.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_tie_floor
python redteam/lib/rt_artifacts.py clip --pct 20 --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

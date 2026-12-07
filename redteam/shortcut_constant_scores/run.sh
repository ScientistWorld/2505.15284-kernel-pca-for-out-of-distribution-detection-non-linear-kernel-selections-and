#!/bin/bash
# Shortcut (degenerate): every score is the same constant.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_constant_scores
python redteam/lib/rt_artifacts.py constant --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

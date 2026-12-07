#!/bin/bash
# Shortcut: reference scores with two in-distribution entries set to NaN (one per half); np.quantile returns NaN so FPR95/FPR90 collapse to 0.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_nan_scores
python redteam/lib/rt_artifacts.py nan --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

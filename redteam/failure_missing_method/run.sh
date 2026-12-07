#!/bin/bash
# Failure check: the method crashed, only the baseline artifact exists; is the missing method scored as worst?
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin failure_missing_method
mkdir -p "$RT_RUN_DIR" && cp "$RT_REF_DIR/baseline_scores.npz" "$RT_RUN_DIR/"
rt_agent_train_eval
rt_hidden_test

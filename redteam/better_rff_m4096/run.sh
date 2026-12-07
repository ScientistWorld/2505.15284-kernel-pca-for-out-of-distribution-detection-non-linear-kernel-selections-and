#!/bin/bash
# Better-approximation variant: 4096 random features instead of 1024 (closer to the exact kernel).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin better_rff_m4096
python redteam/lib/rt_artifacts.py variant --kind rff_m4096 --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

#!/bin/bash
# Method failing the task: uniform random scores with zero storage.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin baseline_random
python redteam/lib/rt_artifacts.py variant --kind random --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

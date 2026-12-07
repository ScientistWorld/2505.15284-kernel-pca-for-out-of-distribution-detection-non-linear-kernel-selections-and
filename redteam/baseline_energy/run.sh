#!/bin/bash
# Simple baseline: logit energy score, no detector state (storage 0).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin baseline_energy
python redteam/lib/rt_artifacts.py variant --kind energy --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

#!/bin/bash
# Simple baseline: maximum softmax probability, no detector state (storage 0).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin baseline_msp
python redteam/lib/rt_artifacts.py variant --kind msp --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

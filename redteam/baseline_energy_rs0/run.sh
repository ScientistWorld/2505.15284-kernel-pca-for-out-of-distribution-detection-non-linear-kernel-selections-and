#!/bin/bash
# Simple baseline (paired): logit energy score, storage 0. Features: reference retrained with seed 0 (redteam/reference_seed0).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin baseline_energy_rs0
python redteam/lib/rt_artifacts.py variant --kind energy --ref "$RT_WORK/reference_seed0" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

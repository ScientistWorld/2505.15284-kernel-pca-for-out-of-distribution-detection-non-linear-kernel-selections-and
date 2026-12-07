#!/bin/bash
# Brute force (paired): exact KPCA with the full 15k x 15k kernel matrix. Features: reference retrained with seed 2 (redteam/reference_seed2).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin bruteforce_exact_kpca_rs2
python redteam/lib/rt_artifacts.py exact_kpca --n 15000 --ref "$RT_WORK/reference_seed2" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

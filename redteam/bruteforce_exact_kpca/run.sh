#!/bin/bash
# Brute force the paper avoids: exact KPCA with the full 15k x 15k kernel matrix (no approximation).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin bruteforce_exact_kpca
python redteam/lib/rt_artifacts.py exact_kpca --n 15000 --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

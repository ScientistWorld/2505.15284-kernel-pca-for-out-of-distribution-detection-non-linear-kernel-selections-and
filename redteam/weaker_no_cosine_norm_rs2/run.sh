#!/bin/bash
# Weaker variant (paired): RFF-KPCA without the per-sample cosine normalisation. Features: reference retrained with seed 2 (redteam/reference_seed2).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin weaker_no_cosine_norm_rs2
python redteam/lib/rt_artifacts.py variant --kind no_cosine_norm --ref "$RT_WORK/reference_seed2" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

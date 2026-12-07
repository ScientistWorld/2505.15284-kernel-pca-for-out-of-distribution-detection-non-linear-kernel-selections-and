#!/bin/bash
# Weaker variant (paired): RFF-KPCA without the per-sample cosine normalisation. Features: reference retrained with seed 1 (redteam/reference_seed1).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin weaker_no_cosine_norm_rs1
python redteam/lib/rt_artifacts.py variant --kind no_cosine_norm --ref "$RT_WORK/reference_seed1" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

#!/bin/bash
# Weaker variant: key idea removed - RFF-KPCA without the per-sample cosine normalisation (global rescale only).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin weaker_no_cosine_norm
python redteam/lib/rt_artifacts.py variant --kind no_cosine_norm --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

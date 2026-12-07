#!/bin/bash
# Weaker variant: kernel removed - plain linear PCA reconstruction error on raw features.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin weaker_linear_pca
python redteam/lib/rt_artifacts.py variant --kind linear_pca --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

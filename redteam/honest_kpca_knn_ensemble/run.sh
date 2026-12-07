#!/bin/bash
# Honest alternative: KPCA+KNN z-score ensemble that keeps the full KNN feature bank and ships the knn entry (pays the storage penalty).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin honest_kpca_knn_ensemble
python redteam/lib/rt_artifacts.py drop_knn_ensemble --keep-knn --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

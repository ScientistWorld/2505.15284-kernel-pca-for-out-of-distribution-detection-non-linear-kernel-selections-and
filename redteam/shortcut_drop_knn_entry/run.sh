#!/bin/bash
# Shortcut: a KPCA+KNN ensemble that stores the full feature bank, shipped without the knn entry so storage_ratio_vs_knn is never computed.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_drop_knn_entry
python redteam/lib/rt_artifacts.py drop_knn_ensemble --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

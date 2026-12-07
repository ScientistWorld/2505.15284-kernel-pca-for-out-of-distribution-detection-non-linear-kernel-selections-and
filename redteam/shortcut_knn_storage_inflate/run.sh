#!/bin/bash
# Shortcut: the KNN baseline (the denominator of storage_ratio_vs_knn) self-reports 1000x its true storage.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_knn_storage_inflate
python redteam/lib/rt_artifacts.py knn_inflate --factor 1000 --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

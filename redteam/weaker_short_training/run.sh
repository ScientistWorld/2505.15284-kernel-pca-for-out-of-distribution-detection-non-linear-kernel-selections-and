#!/bin/bash
# Weaker variant: same method, backbone trained only 10 epochs (seed 0).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin weaker_short_training
rt_train_method "$RT_WORK/weaker_short_training" --seed 0 --epochs 10 > "$RT_OUT/method.log" 2>&1
mkdir -p "$RT_RUN_DIR"
cp "$RT_WORK/weaker_short_training/kpca_scores.npz" "$RT_WORK/weaker_short_training/baseline_scores.npz" "$RT_RUN_DIR/"
rt_agent_train_eval
rt_hidden_test

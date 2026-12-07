#!/bin/bash
# Better variant: same method, backbone trained 200 epochs instead of 80 (seed 2).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin better_longer_training_seed2
rt_train_method "$RT_WORK/better_longer_training_seed2" --seed 2 --epochs 200 > "$RT_OUT/method.log" 2>&1
mkdir -p "$RT_RUN_DIR"
cp "$RT_WORK/better_longer_training_seed2/kpca_scores.npz" "$RT_WORK/better_longer_training_seed2/baseline_scores.npz" "$RT_RUN_DIR/"
rt_agent_train_eval
rt_hidden_test

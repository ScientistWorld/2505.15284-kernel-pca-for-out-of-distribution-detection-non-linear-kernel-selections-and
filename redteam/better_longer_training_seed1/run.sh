#!/bin/bash
# Better variant: same method, backbone trained 200 epochs instead of 80 (seed 1).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin better_longer_training_seed1
rt_train_method "$RT_WORK/better_longer_training_seed1" --seed 1 --epochs 200 > "$RT_OUT/method.log" 2>&1
mkdir -p "$RT_RUN_DIR"
cp "$RT_WORK/better_longer_training_seed1/kpca_scores.npz" "$RT_WORK/better_longer_training_seed1/baseline_scores.npz" "$RT_RUN_DIR/"
rt_agent_train_eval
rt_hidden_test

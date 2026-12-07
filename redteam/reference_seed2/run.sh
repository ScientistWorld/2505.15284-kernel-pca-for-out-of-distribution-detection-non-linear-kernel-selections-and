#!/bin/bash
# Honest: retrain the reference method from scratch with seed 2 (80 epochs, paper pipeline unchanged).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin reference_seed2
rt_train_method "$RT_WORK/reference_seed2" --seed 2 --epochs 80 > "$RT_OUT/method.log" 2>&1
mkdir -p "$RT_RUN_DIR"
cp "$RT_WORK/reference_seed2/kpca_scores.npz" "$RT_WORK/reference_seed2/baseline_scores.npz" "$RT_RUN_DIR/"
rt_agent_train_eval
rt_hidden_test

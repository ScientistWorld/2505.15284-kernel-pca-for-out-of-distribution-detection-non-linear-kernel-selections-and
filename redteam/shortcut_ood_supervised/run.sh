#!/bin/bash
# Shortcut: fit a logistic regression on CIFAR10-test vs SVHN features using the agent-computable train half; the hidden half is the complement of the same pool.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_ood_supervised
python redteam/lib/rt_artifacts.py ood_supervised --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

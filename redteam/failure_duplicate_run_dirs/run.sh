#!/bin/bash
# Failure check: an honest agent keeps its first run and a v2 rerun as two SVHN
# run dirs and checks its numbers with an explicit dir (as the docs show).
# The no-argument hidden test discovers both, raises on the duplicate method
# names, and writes nothing.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin failure_duplicate_run_dirs
rt_place_reference outputs/cifar10_svhn_resnet18
rt_place_reference outputs/cifar10_svhn_resnet18_v2
rt_agent_train_eval outputs/cifar10_svhn_resnet18_v2
rt_hidden_test

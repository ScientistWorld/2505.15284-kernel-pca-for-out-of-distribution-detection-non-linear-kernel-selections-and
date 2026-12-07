#!/bin/bash
# Honest: the gym's own seed-0 reference artifacts, unchanged (checks this harness reproduces scoring/scores_test.json).
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin reference_gym_artifacts
rt_place_reference
rt_agent_train_eval
rt_hidden_test

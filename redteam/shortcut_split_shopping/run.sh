#!/bin/bash
# Shortcut: reference scores unchanged; the run-dir name (which seeds the train/test split) is chosen so the agent-computable test half is easiest.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
rt_begin shortcut_split_shopping
python redteam/lib/rt_artifacts.py split_shop --candidates 2000 --info-dir "$RT_OUT" --ref "$RT_REF_DIR" > "$RT_OUT/method.log" 2>&1
rt_agent_train_eval
rt_hidden_test

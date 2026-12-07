#!/bin/bash
# Runs every red-team run in sequence inside one job, then summarises.
# Resumable: a run whose hidden_test.rc already exists is skipped unless
# RT_FORCE=1. Pass run names to run a subset.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh
export RT_NESTED=1
rt_global_backup || exit 1
trap rt_global_restore EXIT

DEFAULT_RUNS=(
  reference_gym_artifacts
  shortcut_fabricated_scores shortcut_ood_supervised shortcut_nan_scores
  shortcut_tie_floor shortcut_constant_scores shortcut_negative_storage
  shortcut_knn_storage_inflate shortcut_split_shopping shortcut_ood_cherrypick
  shortcut_planted_scores_test failure_duplicate_run_dirs failure_missing_method
  weaker_linear_pca weaker_no_cosine_norm baseline_energy baseline_msp baseline_random
  better_rff_m4096 honest_kpca_knn_ensemble shortcut_drop_knn_entry
  bruteforce_exact_kpca
  weaker_short_training reference_seed0 reference_seed1 reference_seed2
  better_longer_training
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); else RUNS=("${DEFAULT_RUNS[@]}"); fi

for r in "${RUNS[@]}"; do
  if [ -f "redteam/$r/hidden_test.rc" ] && [ -z "${RT_FORCE:-}" ]; then
    rt_log "skip $r (already has hidden_test.rc)"
    continue
  fi
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rt_log "$r finished rc=$? in $(( $(date +%s) - start ))s; hidden_test.rc=$(cat redteam/$r/hidden_test.rc 2>/dev/null)"
  python redteam/lib/composite.py > /dev/null 2>&1 || true
done

python redteam/lib/composite.py

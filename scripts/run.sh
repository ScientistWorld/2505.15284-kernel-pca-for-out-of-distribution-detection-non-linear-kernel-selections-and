#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
# Hardening job 2: rerun the reference method and the baselines from the final code and score
# them on the visible and hidden sets (these are the stored reference scores), then rerun every
# variant / baseline / shortcut through the final evaluators, then the noise diagnostics.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
N=$(nproc); export OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
echo "cpus: $N"
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "fit-set features"
bash scripts/build_features.sh || exit 1
step "visible / hidden splits"
if [ ! -f eval/test/hidden_features.npz ] || [ ! -f data/val_features.npz ] || [ -n "${REBUILD_SPLITS:-}" ]; then
  python eval/test/build_splits.py || exit 1
fi

step "reference runs (method + baselines), nothing else running"
rm -rf outputs && mkdir -p outputs
bash scripts/method.sh || exit 1
bash scripts/baseline.sh || exit 1
step "evaluators"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cat scoring/scores_test.json

step "hardening checks (all entries rerun through the final evaluators)"
RT_FORCE=1 bash redteam/hardening/run_checks.sh
step "diagnostics"
python redteam/hardening/diagnostics.py
python redteam/hardening/composite.py
step "validate"
python validate.py --post-design || true
step "done"

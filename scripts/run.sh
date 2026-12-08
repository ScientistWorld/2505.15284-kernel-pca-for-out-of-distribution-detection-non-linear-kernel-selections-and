#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
# Hardening job: build the frozen-backbone feature sets, rerun the reference method and the
# baselines from the final code, score them on the visible and hidden sets, then run every
# variant / baseline / shortcut through the unchanged evaluators.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
N=$(nproc); export OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
echo "cpus: $N"
# visible OOD validation sources: far-OOD, disjoint from the hidden suite (CIFAR-100 is near-OOD and
# would make the visible set much harder than the hidden one, so it is only extracted as a candidate)
export VAL_GROUPS="${VAL_GROUPS:-lsun_resize imagenet_resize imagenet_crop}"
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "fit-set features"
bash scripts/build_features.sh || exit 1
step "visible / hidden splits"
if [ ! -f eval/test/hidden_features.npz ] || [ ! -f data/val_features.npz ] || [ -n "${REBUILD_SPLITS:-}" ]; then
  python eval/test/build_splits.py --extract-candidates ${VAL_GROUPS:+--val-groups $VAL_GROUPS} || exit 1
fi
cat eval/test/_cache/build_meta.json

step "reference runs (method + baselines)"
rm -rf outputs && mkdir -p outputs
bash scripts/method.sh || exit 1
bash scripts/baseline.sh || exit 1
step "evaluators"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cat scoring/scores_train.json scoring/scores_test.json

step "hardening checks"
bash redteam/hardening/run_checks.sh
step "diagnostics"
python redteam/hardening/diagnostics.py
python redteam/hardening/composite.py
step "validate"
python validate.py --post-design || true
step "done"

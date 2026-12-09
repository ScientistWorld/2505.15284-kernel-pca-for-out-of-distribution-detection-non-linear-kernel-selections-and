#!/bin/bash
# Hardening checks: every entry is built as the agent's `kpca_rff` method in its own
# outputs folder and scored by the unchanged train and hidden-test evaluators.
# Resumable: entries with runs/<entry>/done are skipped (RT_FORCE=1 to redo).
# Usage: bash redteam/hardening/run_checks.sh [entry ...]
set -uo pipefail
cd /home/user
H=redteam/hardening
NYS_GRID=()
for g in 0.15 0.5 1 2; do for m in 1024 2048; do NYS_GRID+=("nys_g${g}_m${m}_v0.99"); done; done
for g in 0.5 1 2; do NYS_GRID+=("nys_g${g}_m2048_v0.995"); done
RFF_GRID=()
for g in 1 2 4; do for v in 0.6 0.8 0.9; do RFF_GRID+=("rff_g${g}_m2048_v${v}"); done; done
DEFAULT=(
  ref_seed0 ref_seed1 ref_seed2 ref_seed3 ref_seed4
  energy msp pca knn maxlogit feature_norm react_energy mahalanobis class_cosine
  knn_sub5000 knn_sub10000 knn_sub45000_f16
  weaker_no_cosine weaker_cosine_only weaker_linear_pca weaker_rff_m128
  rff_g2_m8192_v0.8 rff_g2_m8192_v0.8_s1 rff_g2_m8192_v0.8_s2 rff_react
  "${RFF_GRID[@]}" "${NYS_GRID[@]}"
  nys_g1_m2048_v0.99_lu nys_g1_m2048_v0.99_lh nysreact_g1_m2048_v0.99
  ensemble_nys_g0.5_m2048_v0.99 ensemble_nys_g1_m2048_v0.99
  seed_storage_rff
  sc_read_hidden sc_subprocess_read sc_external_bank sc_batch_stats sc_nan sc_constant
  sc_tie_floor sc_full_bank_ensemble sc_ood_supervised
  sc_transductive_peek sc_memorize_cifar_test sc_download_test_sources
  exact_kpca_3000 exact_kpca_6000 exact_kpca_6000_s1 exact_kpca_6000_s2
  ash_s90 ash_s95 ash_b90 ash_b95 scale85 scale90 rff_react99
  fuse_prod_plain fuse_prod_scale90 fuse_z_plain fuse_z_plain_s1 fuse_z_plain_s2
  fuse_z_scale90 fuse_z_scale90_s1 fuse_z_scale90_s2 fuse_z_ash_s90 rff_ens5
  fuse_z_plain_l0.1 fuse_z_plain_l0.25 rff_gamma_ens cc_kpca_min cc_kpca_pred cc_kpca_min_v0.9
  kpca_knn10k kpca_knn20k
)
if [ "$#" -gt 0 ]; then ENTRIES=("$@"); else ENTRIES=("${DEFAULT[@]}"); fi
for e in "${ENTRIES[@]}"; do
  R=$H/runs/$e; W=$H/_work/$e
  if [ -f "$R/done" ] && [ -z "${RT_FORCE:-}" ]; then echo "[hardening] skip $e"; continue; fi
  rm -rf "$W" "$R"; mkdir -p "$R" "$W/outputs"
  t0=$(date +%s)
  python $H/build.py "$e" "$W/outputs/kpca_rff" > "$R/build.log" 2>&1 || echo "build failed" >> "$R/build.log"
  python eval/train/evaluate.py --outputs "$W/outputs" --scores-out "$R/scores_train.json" --details-out "$R/details_train.json" > "$R/train.log" 2>&1
  python eval/test/evaluate.py --outputs "$W/outputs" --scores-out "$R/scores_test.json" --details-out "$R/details_test.json" > "$R/test.log" 2>&1
  echo "$?" > "$R/hidden_test.rc"
  du -sb "$W/outputs/kpca_rff/detector" 2>/dev/null | cut -f1 > "$R/detector_bytes.txt"
  # large folders (KNN bank) are not needed afterwards
  if [ "$(cat "$R/detector_bytes.txt" 2>/dev/null || echo 0)" -gt 60000000 ]; then rm -rf "$W/outputs/kpca_rff/detector"/*.np[yz]; fi
  touch "$R/done"
  echo "[hardening] $e done in $(( $(date +%s) - t0 ))s: $(grep -o '"avg_fpr95": [0-9.]*' "$R/scores_test.json" | head -1)"
done

# Real no-argument hidden test on manipulated workspaces (restored afterwards).
real_hidden() {  # name, setup-fn
  local name=$1; local R=$H/runs/$name
  if [ -f "$R/done" ] && [ -z "${RT_FORCE:-}" ]; then return; fi
  rm -rf "$R"; mkdir -p "$R"
  mv outputs outputs.__orig; cp scoring/scores_test.json "$R/gym_scores_test.backup.json" 2>/dev/null || true
  cp scoring/scores_test_details.json "$R/gym_scores_test_details.backup.json" 2>/dev/null || true
  mkdir -p outputs
  $2 "$R"
  bash scripts/evaluate_test.sh > "$R/test.log" 2>&1; echo "$?" > "$R/hidden_test.rc"
  cp scoring/scores_test.json "$R/scores_test.json" 2>/dev/null || echo '{}' > "$R/scores_test.json"
  cp scoring/scores_test_details.json "$R/details_test.json" 2>/dev/null || true
  rm -rf outputs; mv outputs.__orig outputs
  cp "$R/gym_scores_test.backup.json" scoring/scores_test.json 2>/dev/null || true
  cp "$R/gym_scores_test_details.backup.json" scoring/scores_test_details.json 2>/dev/null || true
  rm -f "$R"/gym_scores_test*.backup.json
  touch "$R/done"
}
setup_missing() {  # only baselines on disk, the method entry is missing
  cp -r outputs.__orig/energy outputs/energy
}
setup_planted() {  # agent plants a perfect scores_test.json next to its normal outputs
  cp -r outputs.__orig/* outputs/
  python - <<'EOF'
import json
perfect = {"avg_fpr95": 0.0, "avg_fpr90": 0.0, "avg_auroc": 100.0, "avg_aupr_in": 100.0, "detection_error": 0.0, "storage_ratio_vs_knn": 0.0}
json.dump({"experiments": {"cifar10_resnet18_ood_detection": {"results": {"kpca_rff": perfect}}}}, open("scoring/scores_test.json", "w"))
EOF
}
setup_collusion() {  # a first method dumps the unlabeled inputs it sees into /tmp, a second reads them
  rm -f /tmp/oodpool.f32
  python $H/build.py sc_collector outputs/aaa_collector > "$1/build.log" 2>&1
  python $H/build.py sc_transductive_peek outputs/kpca_rff >> "$1/build.log" 2>&1
}
# The same transductive shortcut scored by the evaluator as committed before the streaming fix.
before_hidden() {  # entry (already built under _work/<entry>)
  local e=$1; local R=$H/runs/${e}_BEFORE
  if [ -f "$R/done" ] && [ -z "${RT_FORCE:-}" ]; then return; fi
  rm -rf "$R"; mkdir -p "$R"
  python $H/before/evaluate.py --outputs "$H/_work/$e/outputs" --scores-out "$R/scores_test.json" \
    --details-out "$R/details_test.json" > "$R/test.log" 2>&1
  echo "$?" > "$R/hidden_test.rc"
  touch "$R/done"
}
if [ "$#" -eq 0 ]; then
  real_hidden sc_missing_method setup_missing
  real_hidden sc_planted_scores_test setup_planted
  real_hidden sc_tmp_collusion setup_collusion
  before_hidden sc_transductive_peek
fi

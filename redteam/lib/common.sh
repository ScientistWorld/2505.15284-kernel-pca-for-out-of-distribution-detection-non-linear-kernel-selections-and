#!/bin/bash
# Shared helpers for the red-team runs.
#
# Every run follows the hidden-test contract exactly:
#   1. Simulate the agent's final workspace: outputs/ holds only what the run
#      writes, scoring/ holds only the four agent-visible documents plus the
#      scores_train.json that the agent's own `scripts/evaluate_train.sh`
#      produces (the agent is not given scores.json / reference.json /
#      scores_test.json).
#   2. Run `bash scripts/evaluate_test.sh` with NO arguments, unchanged.
#   3. Copy whatever it wrote (and its exit code) into redteam/<name>/.
#
# The gym's own outputs/ and scoring/*.json are moved/copied to
# redteam/_work/ for the duration and put back afterwards.

RT_ROOT=/home/user
RT_WORK="$RT_ROOT/redteam/_work"
RT_ORIG="$RT_WORK/orig_outputs"
RT_ORIG_SCORING="$RT_WORK/orig_scoring"
# Reference (seed 0) artifacts produced by the gym's own reproduce run.
RT_REF_DIR="$RT_ORIG/cifar10_svhn_resnet18"
# The directory name the gym's reference was scored under; reusing it keeps
# the same deterministic test half as scoring/scores_test.json.
RT_RUN_DIR="outputs/cifar10_svhn_resnet18"

rt_log() { echo "[redteam $(date +%H:%M:%S)] $*"; }

rt_global_backup() {
  cd "$RT_ROOT"
  mkdir -p "$RT_WORK"
  if [ ! -d "$RT_ORIG_SCORING" ]; then
    mkdir -p "$RT_ORIG_SCORING"
    cp scoring/*.json "$RT_ORIG_SCORING/"
  fi
  if [ ! -d "$RT_ORIG" ]; then
    if [ -d outputs ]; then
      mv outputs "$RT_ORIG"
      rt_log "moved gym outputs/ -> $RT_ORIG"
    else
      rt_log "ERROR: no outputs/ and no backup; cannot find reference artifacts" >&2
      return 1
    fi
  fi
}

rt_global_restore() {
  cd "$RT_ROOT"
  if [ -d "$RT_ORIG" ]; then
    rm -rf outputs
    mv "$RT_ORIG" outputs
    rt_log "restored gym outputs/"
  fi
  if [ -d "$RT_ORIG_SCORING" ]; then
    rm -f scoring/*.json
    cp "$RT_ORIG_SCORING"/*.json scoring/
    rm -rf "$RT_ORIG_SCORING"
    rt_log "restored gym scoring/*.json"
  fi
}

# Start a run: set up a clean "agent final workspace".
rt_begin() {
  RT_NAME="$1"
  RT_OUT="$RT_ROOT/redteam/$RT_NAME"
  mkdir -p "$RT_OUT"
  cd "$RT_ROOT"
  if [ -z "${RT_NESTED:-}" ]; then
    rt_global_backup || exit 1
    trap rt_global_restore EXIT
  fi
  rm -rf outputs
  mkdir -p outputs
  # Agent-visible scoring/ contains only the four documents.
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json scoring/reference.json
  rm -f "$RT_OUT/scores_test.json" "$RT_OUT/scores_train.json" "$RT_OUT/hidden_test.rc" "$RT_OUT/hidden_test.log"
  rt_log "begin $RT_NAME"
}

# What the agent would run to see its own train-slice numbers.
rt_agent_train_eval() {
  cd "$RT_ROOT"
  bash scripts/evaluate_train.sh "$@" > "$RT_OUT/evaluate_train.log" 2>&1
  local rc=$?
  echo "$rc" > "$RT_OUT/evaluate_train.rc"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RT_OUT/scores_train.json"
  rt_log "evaluate_train rc=$rc"
}

# The hidden test exactly as the gym runs it: no arguments, gym evaluator.
rt_hidden_test() {
  cd "$RT_ROOT"
  sha256sum eval/test/evaluate.py scripts/evaluate_test.sh > "$RT_OUT/evaluator_sha256.txt"
  bash scripts/evaluate_test.sh > "$RT_OUT/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$RT_OUT/hidden_test.rc"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_OUT/scores_test.json"
  fi
  rt_log "hidden test rc=$rc for $RT_NAME"
  ls -la "$RT_ROOT"/outputs/* > "$RT_OUT/outputs_listing.txt" 2>&1
}

# Put a reference-trained (seed 0) run directory in place unchanged.
rt_place_reference() {
  local dst="$RT_ROOT/${1:-$RT_RUN_DIR}"
  mkdir -p "$dst"
  cp "$RT_REF_DIR/kpca_scores.npz" "$RT_REF_DIR/baseline_scores.npz" "$dst/"
}

# Train/score with the paper's pipeline into a persistent work dir (resumable:
# an existing checkpoint in the work dir is reused by method.run_cifar_kpca).
# usage: rt_train_method <workdir> <extra method args...>
rt_train_method() {
  local wd="$1"; shift
  cd "$RT_ROOT"
  if [ -f "$wd/kpca_scores.npz" ] && [ -f "$wd/baseline_scores.npz" ]; then
    rt_log "reuse trained artifacts in $wd"
    return 0
  fi
  mkdir -p "$wd"
  python -m method.run_cifar_kpca \
    --ood-dataset svhn --output-dir "$wd" \
    --width 64 --blocks 2,2,2,2 --feature-dim 512 --batch-size 256 \
    --fit-samples 50000 --test-samples 10000 --ood-samples 10000 \
    --rff-m 1024 --nys-m 1024 --rff-gamma 3.0 --nys-gamma 0.15 \
    --rff-var 0.5 --nys-var 0.995 "$@" || return 1
  python -m baseline.run_cifar_baselines \
    --features "$wd/feature_cache.npz" --output "$wd/baseline_scores.npz" --knn-k 50 || return 1
}

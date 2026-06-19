#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

infer_output_dir() {
  local previous=""
  for arg in "$@"; do
    if [ "$previous" = "--output" ]; then
      dirname "$arg"
      return
    fi
    case "$arg" in
      --output=*)
        dirname "${arg#--output=}"
        return
        ;;
    esac
    previous="$arg"
  done
  printf '%s\n' "outputs/cifar10_cifar100"
}

EVAL_DIR="${RUN_DIR:-$(infer_output_dir "$@")}"
python -m baseline.run_cifar_baselines "$@"
bash scripts/evaluate.sh "$EVAL_DIR"

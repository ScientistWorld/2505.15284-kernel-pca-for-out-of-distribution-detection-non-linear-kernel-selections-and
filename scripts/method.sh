#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

infer_output_dir() {
  local previous=""
  for arg in "$@"; do
    if [ "$previous" = "--output-dir" ]; then
      printf '%s\n' "$arg"
      return
    fi
    case "$arg" in
      --output-dir=*)
        printf '%s\n' "${arg#--output-dir=}"
        return
        ;;
    esac
    previous="$arg"
  done
  printf '%s\n' "outputs/cifar10_cifar100"
}

EVAL_DIR="${RUN_DIR:-$(infer_output_dir "$@")}"
python -m method.run_cifar_kpca "$@"
ALLOW_MISSING_KNN=1 bash scripts/evaluate.sh "$EVAL_DIR"

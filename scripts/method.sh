#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.run_cifar_kpca "$@"
bash scripts/evaluate.sh "${RUN_DIR:-outputs/cifar10_cifar100}"

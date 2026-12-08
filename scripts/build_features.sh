#!/bin/bash
# Extract frozen-backbone features of the CIFAR-10 training set (the detector fit set) into
# data/downloads/features/cifar10_train.npz. Idempotent; CPU is enough (a few minutes).
set -euo pipefail
cd /home/user
python -m data.build_train_features "$@"

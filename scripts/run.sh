#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

RUN_DIR=outputs/cifar10_svhn bash scripts/baseline.sh \
  --features outputs/cifar10_svhn/feature_cache.npz \
  --output outputs/cifar10_svhn/baseline_scores.npz \
  --knn-k 50

bash scripts/evaluate.sh outputs/cifar10_svhn

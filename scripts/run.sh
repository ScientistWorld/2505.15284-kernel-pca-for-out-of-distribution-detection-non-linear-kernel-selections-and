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

RUN_DIR=outputs/cifar10_svhn bash scripts/method.sh \
  --ood-dataset svhn \
  --output-dir outputs/cifar10_svhn \
  --checkpoint-path outputs/cifar10_cifar100/cifar_resnet.pt \
  --fit-samples 20000 \
  --test-samples 10000 \
  --ood-samples 10000 \
  --rff-m 512 \
  --nys-m 512 \
  --rff-gamma 2.0 \
  --nys-gamma 0.5 \
  --rff-var 0.55 \
  --nys-var 0.995

RUN_DIR=outputs/cifar10_svhn bash scripts/baseline.sh \
  --features outputs/cifar10_svhn/feature_cache.npz \
  --output outputs/cifar10_svhn/baseline_scores.npz

bash scripts/evaluate.sh outputs/cifar10_svhn

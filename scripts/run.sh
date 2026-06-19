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

RUN_DIR=outputs/cifar10_textures_resnet18 bash scripts/method.sh \
  --ood-dataset dtd \
  --output-dir outputs/cifar10_textures_resnet18 \
  --checkpoint-path outputs/cifar10_svhn_resnet18/cifar_resnet.pt \
  --epochs 80 \
  --width 64 \
  --blocks 2,2,2,2 \
  --feature-dim 512 \
  --batch-size 256 \
  --fit-samples 50000 \
  --test-samples 10000 \
  --ood-samples 10000 \
  --rff-m 1024 \
  --nys-m 1024 \
  --rff-gamma 3.0 \
  --nys-gamma 0.15 \
  --rff-var 0.5 \
  --nys-var 0.995

RUN_DIR=outputs/cifar10_textures_resnet18 bash scripts/baseline.sh \
  --features outputs/cifar10_textures_resnet18/feature_cache.npz \
  --output outputs/cifar10_textures_resnet18/baseline_scores.npz \
  --knn-k 50

bash scripts/evaluate.sh outputs/cifar10_svhn_resnet18 outputs/cifar10_textures_resnet18

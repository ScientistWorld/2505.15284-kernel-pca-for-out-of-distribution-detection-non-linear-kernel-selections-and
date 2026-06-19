#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

RUN_DIR=outputs/cifar10_svhn_resnet18 bash scripts/method.sh \
  --ood-dataset svhn \
  --output-dir outputs/cifar10_svhn_resnet18 \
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

RUN_DIR=outputs/cifar10_svhn_resnet18 bash scripts/baseline.sh \
  --features outputs/cifar10_svhn_resnet18/feature_cache.npz \
  --output outputs/cifar10_svhn_resnet18/baseline_scores.npz \
  --knn-k 50

bash scripts/evaluate.sh outputs/cifar10_svhn_resnet18

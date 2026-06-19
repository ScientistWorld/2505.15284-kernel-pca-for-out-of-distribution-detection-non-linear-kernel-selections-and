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

python eval/evaluate_ood.py \
  --run-dir outputs/cifar10_svhn_resnet18 outputs/cifar10_textures_resnet18 \
  --include-nystrom \
  --scores-out scoring/scores.json
cat scoring/scores.json

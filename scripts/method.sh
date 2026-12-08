#!/bin/bash
# Run the paper's method: Cosine-Gaussian KPCA with random Fourier features, fitted on CIFAR-10
# training features of the frozen backbone (paper's CIFAR-10 setting: gamma=2, M=2048, ratio=0.8),
# exported to outputs/kpca_rff/detector/, then scored on the visible validation set.
# Extra arguments are passed to method.run_kpca (e.g. --approx nystrom --name kpca_nys).
set -euo pipefail
cd /home/user
bash scripts/build_features.sh
python -m method.run_kpca --name kpca_rff --approx rff --gamma 2 --M 2048 --exp-var 0.8 --seed 0 "$@"
bash scripts/evaluate.sh

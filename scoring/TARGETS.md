# Evaluation Targets

## Primary: cifar10_svhn_standard_ood_detection

Tests whether a detector trained from CIFAR10 in-distribution features can reject SVHN images, one of the CIFAR10 OOD datasets reported in the paper.

- **Metric**: `avg_fpr95` (lower is better)
- **Secondary metric**: `avg_auroc` (higher is better)
- **Constraint metric**: `storage_ratio_vs_knn` (lower is better), measuring inference-state storage relative to KNN.
- **Run**: `bash scripts/evaluate.sh outputs/cifar10_svhn_resnet18`

The packaged score contract is intentionally limited to this reproduced core setting. Additional OOD families may be used for exploratory analysis, but they are not part of the accepted benchmark baseline unless their reproduced numbers pass the same paper-consistency checks.

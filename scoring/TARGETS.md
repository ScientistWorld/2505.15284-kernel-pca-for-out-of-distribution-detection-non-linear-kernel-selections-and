# Evaluation Targets

## Primary: cifar10_cifar100_standard_ood_detection

Tests whether a detector trained from CIFAR10 in-distribution features can reject visually related but out-of-distribution CIFAR100 images.

- **Metric**: `avg_fpr95` (lower is better)
- **Secondary metric**: `avg_auroc` (higher is better)
- **Constraint metric**: `storage_ratio_vs_knn` (lower is better), measuring inference-state storage relative to KNN.
- **Run**: `bash scripts/evaluate.sh outputs/cifar10_cifar100`

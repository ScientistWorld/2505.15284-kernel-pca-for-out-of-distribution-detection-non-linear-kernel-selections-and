# Evaluation Targets

## Primary: cifar10_svhn_standard_ood_detection

Tests whether a detector trained from CIFAR10 in-distribution features can reject SVHN images, one of the CIFAR10 OOD datasets reported in the paper.

- **Metric**: `avg_fpr95` (lower is better)
- **Secondary metric**: `avg_auroc` (higher is better)
- **Constraint metric**: `storage_ratio_vs_knn` (lower is better), measuring inference-state storage relative to KNN.
- **Run**: `bash scripts/evaluate.sh outputs/cifar10_svhn_resnet18`

## Extension: cifar10_textures_standard_ood_detection

Tests the same CIFAR10 detector against resized DTD/Textures images, another OOD family from the paper's CIFAR suite. This target is included to expose whether improvements on SVHN transfer to a texture-shift setting.

- **Metric**: `avg_fpr95` (lower is better)
- **Secondary metric**: `avg_auroc` (higher is better)
- **Constraint metric**: `storage_ratio_vs_knn` (lower is better), measuring inference-state storage relative to KNN.
- **Run**: `bash scripts/evaluate.sh outputs/cifar10_svhn_resnet18 outputs/cifar10_textures_resnet18`

# Scientist Constraints

## Model

Use the provided CIFAR ResNet-style backbone family and feature dimensionality for this benchmark. The paper's question is post-hoc feature-space OoD scoring, so replacing the backbone with a much larger pretrained vision model would confound detector improvements with representation scaling.

## Data

Use CIFAR10 training data to fit the in-distribution classifier and detector state. Use CIFAR10 test data as in-distribution evaluation and SVHN or DTD/Textures test images as out-of-distribution evaluation. Do not use OOD labels or images to fit detector parameters, thresholds, or hyperparameters.

## Evaluation

Submit score arrays in the same artifact format consumed by `scripts/evaluate.sh`. The evaluator must compute FPR95 and AUROC from per-sample scores, not from copied paper values or aggregate logs.

Report detector inference-state storage through the output artifacts. The benchmark scores `storage_ratio_vs_knn`, so a method cannot satisfy the paper's efficiency claim by retaining the full training feature set.

## Compliance Checklist

- [ ] Detector fitting uses CIFAR10 training data only
- [ ] CIFAR10 test and OOD evaluation splits are not used for training
- [ ] Backbone size is not increased beyond the provided ResNet-style benchmark model
- [ ] `scripts/evaluate.sh` writes metrics from score arrays
- [ ] `storage_ratio_vs_knn` is computed from artifacts, not copied from the paper

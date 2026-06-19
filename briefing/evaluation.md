# Evaluation

## Metrics

The benchmark uses standard OoD detection metrics computed from scalar detector scores, where larger scores mean "more likely in-distribution."

- **FPR95 / avg_fpr95**: the percentage of OoD samples incorrectly accepted as in-distribution when the threshold is set so that 95% of in-distribution test samples are accepted. Lower is better.
- **AUROC / avg_auroc**: area under the ROC curve for separating in-distribution from OoD scores. Higher is better.
- **storage_ratio_vs_knn**: detector inference-state storage divided by the KNN baseline storage in the same run. Lower is better and captures the paper's memory-efficiency constraint without using hardware-dependent wall-clock time.

## Baselines and Targets

The paper's CIFAR10 appendix reports standard-training ResNet18 averages over SVHN, LSUN, iSUN, Textures, and Places365. KNN is the main feature-distance baseline, with 30.77 FPR95 and 94.15 AUROC. The paper's two reported detector variants improve those averages to 27.34/94.95 and 25.73/95.25.

This reproduction uses CIFAR10 test images as in-distribution and SVHN test images as the minimum public OOD dataset from the paper's CIFAR10 suite. Exact numbers are not expected to match the paper's multi-dataset average, but the comparison should still show whether detectors separate shifted images better than simple feature-space baselines.

## Evaluation Protocol

Produce per-sample score arrays under an output run directory, then run `bash scripts/evaluate.sh <run-dir>`. The evaluator reads score artifacts only and writes `scoring/scores.json`; it does not import or rerun a detector. For fair comparison, use the fixed CIFAR10 training split for detector fitting, CIFAR10 test split for in-distribution evaluation, and SVHN or DTD/Textures for OoD evaluation.

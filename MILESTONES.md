# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-19 17:23] - method_runs
- Ran the paper's Cosine-Gaussian KPCA detector end-to-end on CIFAR10 features with CIFAR100 as OoD.
- Produced method artifacts and evaluator-readable scores for both RFF and energy-selected Nyström variants.

### [2026-06-19 19:57] - core_claim
- Trained a stronger ResNet18-style CIFAR10 backbone and reran the minimum CIFAR10/SVHN OoD protocol.
- KPCA-RFF improved over the corrected KNN baseline on primary FPR95 while using much less detector state, supporting the paper's central accuracy-efficiency claim on a scaled public setting.

## Stop Justification
- Completed the packaged minimum reproduction at milestone `core_claim`.

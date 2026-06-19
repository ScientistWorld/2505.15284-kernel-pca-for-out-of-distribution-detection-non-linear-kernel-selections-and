# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-19 17:23] - method_runs
- Ran the paper's Cosine-Gaussian KPCA detector end-to-end on CIFAR10 features with CIFAR100 as OoD.
- Produced method artifacts and evaluator-readable scores for both RFF and energy-selected Nyström variants.

### [2026-06-19 19:57] - core_claim
- Trained a stronger ResNet18-style CIFAR10 backbone and reran the minimum CIFAR10/SVHN OoD protocol.
- KPCA-RFF improved over the corrected KNN baseline on primary FPR95 while using much less detector state, supporting the paper's central accuracy-efficiency claim on a scaled public setting.

### [2026-06-19 20:25] - core_claim
- Continuation audit verified that `method/` implements the paper's feature-space Cosine-Gaussian KPCA computation rather than a surrogate.
- Confirmed `eval/` is method-independent, reads saved score artifacts, recomputes FPR95/AUROC/storage metrics, and passes `python validate.py --compare`.

## Stop Justification
- Completed the packaged minimum reproduction at milestone `core_claim`.

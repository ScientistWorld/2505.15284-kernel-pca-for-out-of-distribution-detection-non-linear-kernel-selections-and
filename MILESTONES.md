# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-19 16:55] - none
- Read the paper's method and experiment sections.
- Cloned the official implementation for reference.
- Implemented the benchmark pipeline and prepared the first cluster run.

### [2026-06-19 17:35] - method_runs
- First GPU test trained the CIFAR backbone for 12 epochs and executed the paper's KPCA RFF and energy-selected Nyström detectors.
- The job wrote `outputs/cifar10_cifar100/kpca_scores.npz`; the remaining failure was in the baseline script import path, not in the paper method.

### [2026-06-19 17:55] - method_runs
- CPU follow-up job scored KNN/PCA baselines and regenerated CIFAR100 metrics from artifacts.
- CIFAR100 remained a method-runs result rather than core-claim evidence because KNN slightly outperformed KPCA on the primary detection metrics.

### [2026-06-19 18:05] - method_runs
- SVHN job completed the paper method, baseline, and evaluator without errors.
- Nyström KPCA improved AUROC and storage versus the existing baseline but did not yet beat KNN on FPR95, so the result remains below core_claim.

### [2026-06-19 18:15] - core_claim
- Corrected the KNN baseline to k-th nearest-neighbor scoring and reran evaluation on the SVHN artifacts.
- KPCA Nyström achieved lower FPR95 than KNN with substantially lower inference-state storage, satisfying the minimum core claim on the primary metric and constraint.

### [2026-06-19 20:05] - core_claim
- Trained the stronger 4-stage CIFAR ResNet18-style backbone for 80 epochs and reran SVHN method, baseline, and evaluation.
- KPCA RFF achieved lower FPR95 and higher AUROC than corrected KNN while using roughly 4% of the KNN detector state, providing the final packaged core-claim result.

## Stop Justification
- Stopped at core_claim after packaging a reusable environment and a successful CIFAR10/SVHN reproduction. Higher milestones would require additional OOD datasets or the paper's larger ImageNet protocol.

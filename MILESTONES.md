# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-19 20:08] - core_claim
- Completed a scaled CIFAR10/SVHN reproduction of the paper's actual Cosine-Gaussian KPCA detector.
- The final scored run uses the explicit RFF KPCA path and a corrected k-th KNN baseline on the same cached CIFAR ResNet18-style features.
- Reproduced scores support the central claim on the primary metric and storage constraint: KPCA-RFF improves FPR95 over KNN while retaining far less detector state.

## Stop Justification
- Completed at milestone `core_claim`.

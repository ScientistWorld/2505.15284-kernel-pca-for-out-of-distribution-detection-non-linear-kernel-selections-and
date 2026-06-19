# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-19 20:23] - core_claim
- Job `25139195-88f` completed the Textures/DTD extension without errors.
- The RFF KPCA variant did not beat KNN on Textures/DTD, so this does not justify `core_claim_plus`.
- Submitted a zero-GPU artifact-only scoring job to include the already-computed Nyström results before final wrap-up.

### [2026-06-19 20:15] - core_claim
- Continuation audit verified that the implementation is the paper's actual Cosine-Gaussian KPCA detector, not a surrogate.
- Fixed wrapper-script output-directory handling so standalone method and baseline runs evaluate the artifacts they just wrote.
- Added a Textures/DTD OOD setting and submitted it as an extension attempt; milestone remains `core_claim` until that job returns scores.

### [2026-06-19 20:08] - core_claim
- Completed a scaled CIFAR10/SVHN reproduction of the paper's actual Cosine-Gaussian KPCA detector.
- The final scored run uses the explicit RFF KPCA path and a corrected k-th KNN baseline on the same cached CIFAR ResNet18-style features.
- Reproduced scores support the central claim on the primary metric and storage constraint: KPCA-RFF improves FPR95 over KNN while retaining far less detector state.

## Stop Justification
- Not stopped. Current submission scores already-computed Nyström artifacts to check whether any implemented paper variant supports the additional Textures/DTD setting.

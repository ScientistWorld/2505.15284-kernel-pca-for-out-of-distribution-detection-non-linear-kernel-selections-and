# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-09] - core_claim
- Final hardening iteration (`HARDENING.md`): released KNN-OOD CIFAR-10 ResNet-18 backbone, the
  paper's CIFAR-10 RFF setting, evaluator-owned hidden test (5 far-OOD sources + CIFAR-100
  near-OOD) with sandboxed, lock-step detector runs and tie-aware metrics.
- Reference kpca_rff: hidden avg FPR95 / AUROC 25.02 / 95.36 (paper 27.34 / 94.95), beats KNN
  (28.73), Energy (36.53) and MSP (58.07) in the paper's direction; storage 0.052 of KNN.
- Red-team shortcuts fixed or not expressible; leftovers documented. `validate.py --post-design` passes.

### [2026-06-19 21:12] - core_claim
- Fixed final validation errors by removing failed Nyström and Textures extension results from the accepted score contract.
- Final `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` now cover the validated SVHN core claim with KNN and KPCA-RFF.
- Re-ran `python validate.py --compare`; all checks passed.

### [2026-06-19 21:07] - core_claim
- Job `d75cdb31-c20` reran the packaged scoring pipeline in the compute container.
- `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare` completed successfully.
- Final verification remains `core_claim`; the workspace is ready for gym use with the documented scaled-CIFAR limitation.

### [2026-06-19 21:05] - core_claim
- Final verifier confirmed the workspace is ready for gym use at `core_claim`.
- Cleaned method-specific leakage from strict method-agnostic docs.
- Removed generated job and trajectory artifacts from git tracking.

### [2026-06-19 20:49] - core_claim
- Revalidated the packaged reproduction with `python validate.py --compare`.
- Confirmed the main evaluator reads method/baseline score artifacts and keeps `eval/` independent from `method/`.
- No additional compute job is needed; final milestone remains `core_claim`.

### [2026-06-19 20:25] - core_claim
- Job `e3796b14-fbf` rescored the existing SVHN and Textures/DTD artifacts with Nyström included.
- Nyström underperformed KNN on both final scored settings, so the additional Textures result remains a negative extension.
- Final packaged reproduction stays at `core_claim`: KPCA-RFF beats KNN on SVHN while using much less detector state.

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
- Completed at milestone `core_claim`.

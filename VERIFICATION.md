# Verification Report

## Assessment (hardening iteration, 2026-12-09)

- **Implementation:** `method/kpca_detector.py` implements the paper's Cosine-Gaussian KPCA
  (cosine normalisation, RFF / energy-selected Nystrom kernel maps, PCA reconstruction error), on
  the paper's own released CIFAR-10 ResNet-18 backbone. Not a surrogate.
- **Reproduction:** hidden-test avg FPR95 / AUROC 25.02 / 95.36 against the paper's 27.34 / 94.95
  for KPCA_rff; KNN 28.73 / 94.66 (paper 30.77 / 94.15); Energy 36.53 (paper 38.02); MSP 58.07
  (paper 57.67). The paper's direction holds and its effects are far above the seed noise.
- **Evaluation integrity:** the evaluators own inputs, labels, metrics and storage, and run the
  detectors in a sandbox; the red-team shortcuts from `REDTEAM.md` are fixed or no longer
  expressible (`HARDENING.md`). Remaining rule-forbidden shortcuts are listed there.
- **Validation:** `python validate.py --post-design` passes (heuristic warnings only: the
  evaluators use a fixed RNG for chunk orders and split building, and run detector folders, by
  design).

## Final Judgment

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium-high for the CIFAR-10 far-OOD claim and the storage constraint
- Key limitation: CIFAR-10 setting only; leftover rule-forbidden shortcuts need grader review.

# Progress

## Current state (hardening iteration, 2026-12-09)

The gym was rebuilt after the red-team audit (`REDTEAM.md`); details and all before/after numbers
are in `HARDENING.md`.

- **Backbone:** the released CIFAR-10 ResNet-18 (CE) checkpoint from the KNN-OOD authors, the one
  the paper uses (Table 7). Frozen; features are 512-d, stored float16 (`data/backbone.py`).
- **Method:** the paper's Cosine-Gaussian KPCA with random Fourier features
  (`method/kpca_detector.py`, `method/run_kpca.py`): cosine normalisation, RFF map of the Gaussian
  kernel (gamma=2, M=2048), PCA keeping 80% explained variance, score = negative reconstruction
  error. The Nystrom variant with low-energy landmarks is implemented and checked as a variant.
- **Baselines:** energy, MSP, linear PCA (`baseline/run_baselines.py`).
- **Evaluation:** methods ship detector folders; `eval/train/evaluate.py` (visible set) and
  `eval/test/evaluate.py` (hidden test) run them in a sandbox and compute every number.
  Two experiments from one run: far-OOD (weight 0.7, the paper's benchmark) and CIFAR-100
  near-OOD (weight 0.3, added for headroom).

## Results (hidden test, reference = seed 0)

| method | far FPR95 / AUROC | near FPR95 / AUROC | storage vs KNN |
|---|---|---|---|
| kpca_rff (reference) | 25.02 / 95.36 | 56.06 / 88.74 | 0.052 |
| KNN, full bank (diagnostic, above the cap) | 28.73 / 94.66 | 51.43 / 89.82 | 1.0 |
| energy | 36.53 / 93.30 | 49.33 / 89.90 | 0 |
| MSP | 58.07 / 90.92 | 65.35 / 88.43 | 0 |
| linear PCA | 80.97 / 67.45 | 93.29 / 54.41 | 0.0004 |

Paper (Table 7): KPCA_rff 27.34 / 94.95, KNN 30.77 / 94.15, Energy 38.02 / 93.05, MSP 57.67 / 90.86.
Seed std of the reference (RFF seeds 0-4): 0.87 FPR95 far.

## Remaining / limitations

- Leftover rule-forbidden shortcuts (memorising public CIFAR-10 test, outlier exposure on public
  OOD data, native-code sandbox escapes): see `HARDENING.md`.
- The paper's ImageNet setting is not reproduced; the gym is the paper's CIFAR-10 setting.
- Hidden OOD sources are subsampled to 3,000 images each to keep the test light.

## Deviations from paper

- CIFAR-10 setting only (the paper's appendix benchmark), with OOD sources subsampled.
- Reference is the RFF variant; the paper's CIFAR-10 best is Nystrom (25.73), which here scores
  25.25-25.78 at about 5x the storage and is kept as a variant.
- The near-OOD (CIFAR-100) experiment is not in the paper; it was added for headroom.

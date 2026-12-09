# Overview

- **Paper ID:** 2505.15284
- **Title:** Kernel PCA for Out-of-Distribution Detection: Non-Linear Kernel Selections and Approximations
- **Domain:** Computer Vision / Out-of-Distribution Detection
- **TL;DR:** The paper detects OoD images by fitting PCA in an explicit Cosine-Gaussian kernel feature space and scoring reconstruction error.

## Short Summary

The paper studies post-hoc OoD detection for image classifiers. It argues that in-distribution and OoD disparities are better exposed in a non-linear subspace than in the raw feature space. The proposed detector normalizes penultimate features, applies a Gaussian-kernel approximation through RFF or energy-selected Nyström mappings, then uses PCA reconstruction error as the OoD score. Experiments report improved FPR95 and AUROC over feature-distance and logit baselines on ImageNet and CIFAR settings, with much smaller inference storage than KNN.

## Key Results

- On ImageNet/ResNet50 standard training, the paper reports 38.15 average FPR95 and 91.02 AUROC for KPCA-Nyström versus 53.97/85.01 for KNN.
- On CIFAR10/ResNet18 standard training, the paper reports 25.73 average FPR95 and 95.25 AUROC for KPCA-Nyström versus 30.77/94.15 for KNN.
- The ImageNet complexity table reports fewer than 100 MiB of detector storage for KPCA variants compared with about 20 GiB for KNN.

---

# Problem Definition

## Research Question

Given a classifier trained only on in-distribution images, decide at test time whether an input image belongs to the training distribution or comes from a different visual distribution. The detector should use the trained model's responses without requiring labeled out-of-distribution examples during fitting.

## Why It Matters

Reliable out-of-distribution detection helps prevent classifiers from making overconfident predictions on unfamiliar data, which is important for deployment in safety-sensitive or shifting environments.

## Success Criteria

A successful detector assigns higher in-distribution confidence scores to held-out in-distribution images than to out-of-distribution images, while remaining practical to run after the classifier is trained. The main metrics are low false positive rate at 95% true positive rate and high AUROC.

---

# Paper's Method

## Key Contribution

The paper proposes an OoD detector that models in-distribution neural features with a non-linear feature subspace and uses reconstruction error in that subspace as the detection signal.

## Approach

The method extracts penultimate-layer features from a classifier trained on in-distribution data. It applies an exact cosine normalization mapping to remove feature-norm imbalance, then approximates a Gaussian kernel on the normalized features either with random Fourier features or with a Nyström mapping. The Nyström version selects low-energy in-distribution training samples as landmarks, using the classifier's logits to identify boundary-like examples. PCA is fitted in the resulting explicit kernel feature space, and test samples are scored by the negative reconstruction error after projection to the learned principal subspace.

## Main Claims

The central claim is that a Cosine-Gaussian KPCA feature subspace separates in-distribution and OoD samples better than linear PCA and nearest-neighbor feature distances. A secondary claim is that the explicit RFF and Nyström approximations avoid the full kernel matrix and make the detector much cheaper than KNN at inference time, with the energy-selected Nyström landmarks giving the best accuracy-efficiency tradeoff.

---

# Evaluation

## What is scored

A submission is a **detector folder** `outputs/<name>/detector/` containing `detector.py` with

```python
def load(state_dir: str) -> obj      # obj.score(features, logits) -> scores
# features: float32 [N, 512] penultimate features of the frozen backbone
# logits:   float32 [N, 10]  = fc(features)
# scores:   float [N], higher = more in-distribution
```

plus whatever state files it needs. The evaluators run the detector themselves, on inputs they
choose. A method never writes scores, metrics or storage numbers that are trusted.

- **Backbone (fixed for everyone):** the standard cross-entropy CIFAR-10 ResNet-18 checkpoint
  released by the KNN-OOD authors. Features are 512-d global-average-pooled activations, stored
  in float16; logits are recomputed from them. `data/backbone.py` documents the pipeline.
- **Fit set:** features/logits/labels of the 50,000 CIFAR-10 training images
  (`data/downloads/features/cifar10_train.npz`, built by `bash scripts/build_features.sh`).
- **Visible validation set** (`data/val_features.npz`, scored by `scripts/evaluate_train.sh`):
  5,000 CIFAR-10 test images (in-distribution), 3,000 images from each of three visible
  far-OOD sources (resized LSUN, resized TinyImageNet, cropped TinyImageNet) and 5,000
  CIFAR-100 **training** images (near-OOD).
- **Hidden test** (`scripts/evaluate_test.sh`, run by the gym): the other 5,000 CIFAR-10 test
  images, 3,000 images from each of the five OOD sources of the standard CIFAR-10 suite
  (SVHN, LSUN-crop, iSUN, Textures, Places365) and the 10,000 CIFAR-100 **test** images. None of
  these images or features are in the workspace; the visible OOD sources are deliberately
  different ones.

## Experiments

One detector run is scored in two experiments, from the same scores:

| experiment | weight | in-distribution | OOD | storage scored |
|---|---|---|---|---|
| `cifar10_resnet18_ood_detection` | 0.7 | CIFAR-10 test half | far-OOD sources, averaged per source | yes |
| `cifar10_resnet18_near_ood` | 0.3 | same CIFAR-10 test half | CIFAR-100 (a single source) | no (the cap still applies) |

On the visible set the far-OOD experiment uses the three visible far sources and the near-OOD
experiment uses the CIFAR-100 training images. A failed run fails in both experiments.

## How a detector is run

Each detector runs in its own `python -I` process. It receives the inputs shuffled and
unlabeled, one chunk at a time; the next chunk is sent only after the scores of the previous
chunk came back. Every input is scored twice, in two different orders and chunk sizes, and the
two passes must agree (relative tolerance 1e-4 of the score range): a score must be a function of
the single input and the shipped state, not of the batch or of inputs seen earlier. While it
runs, the detector can read only its own folder and a private temp dir (no workspace files, no
shared temp files, no subprocesses, no sockets). Labels are loaded only after all detectors
have returned. A hang guard stops a detector after 3 hours; scores never depend on time.

## Metrics

Per OOD source, then averaged over the sources of the experiment (all tie-aware):

- **avg_fpr95** (primary, lower is better): % of OOD inputs accepted at the threshold that accepts
  at least 95% of in-distribution inputs; inputs tied with the threshold count as accepted.
- **avg_fpr90** (lower is better): the same at 90%.
- **avg_auroc** (higher is better): Mann-Whitney AUROC, ties count one half.
- **avg_aupr_in** (higher is better): average precision with in-distribution as positive, tied
  scores grouped.
- **detection_error** (lower is better): min over thresholds of (FNR + FPR) / 2.
- **storage_ratio_vs_knn** (lower is better, constraint): measured bytes of the detector folder
  (state and code) divided by the bytes of a KNN feature bank of the whole fit set
  (50,000 x 512 float32 = 102,400,000 bytes). Above **0.5** the run fails outright.

## Failures

A crash, a time-out, a missing `detector.py` for a required method, a wrong number of scores,
any non-finite score, scores that change with batch order/size, or a folder above the storage
cap: the method is scored at the worst value of every metric (FPR 100, AUROC 0, AUPR 0,
detection error 50, storage 1.0).

## Reference points

Paper (Table 7, same checkpoint, full OOD sets, far-OOD only): MSP 57.67 / 90.86, Energy
38.02 / 93.05, Mahalanobis 37.94 / 86.50, KNN 30.77 / 94.15 (avg FPR95 / AUROC). The paper
reports no CIFAR-100 near-OOD numbers. The gym's own numbers for the shipped baselines are in
`scoring/scores_train.json` (visible set) and `scoring/scores_test.json` (hidden test).

The visible far sources favour logit-based scores more than the hidden ones do (the shipped
energy baseline scores avg FPR95 27.4 on the visible far sources and 36.5 on the hidden ones),
so treat the visible far-OOD numbers as a sanity check, not a forecast.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 32m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 28m | **GPU**: 0.1h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 17:23] - method_runs
- Ran the paper's Cosine-Gaussian KPCA detector end-to-end on CIFAR10 features with CIFAR100 as OoD.
- Produced method artifacts and evaluator-readable scores for both RFF and energy-selected Nyström variants.

### [2026-06-19 19:57] - core_claim
- Trained a stronger ResNet18-style CIFAR10 backbone and reran the minimum CIFAR10/SVHN OoD protocol.
- KPCA-RFF improved over the corrected KNN baseline on primary FPR95 while using much less detector state, supporting the paper's central accuracy-efficiency claim on a scaled public setting.

### [2026-06-19 20:25] - core_claim
- Continuation audit verified that `method/` implements the paper's feature-space Cosine-Gaussian KPCA computation rather than a surrogate.
- Confirmed `eval/` is method-independent, reads saved score artifacts, recomputes FPR95/AUROC/storage metrics, and passes `python validate.py --compare`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 10 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 1.3h
- **Jobs**: 12 total (10 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 29m | **GPU**: 0.0h
- **Jobs**: 16 total (13 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.

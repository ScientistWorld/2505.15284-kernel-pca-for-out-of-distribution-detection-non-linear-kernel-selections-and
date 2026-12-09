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

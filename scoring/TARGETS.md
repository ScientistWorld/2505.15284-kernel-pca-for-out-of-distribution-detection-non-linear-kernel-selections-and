# Evaluation Targets

## Primary: cifar10_resnet18_ood_detection (weight 0.7)

Post-hoc OOD detection with CIFAR-10 as in-distribution and the frozen released CIFAR-10
ResNet-18 (standard cross-entropy training). Hidden test: 5,000 held-out CIFAR-10 test images vs
3,000 images from each of SVHN, LSUN-crop, iSUN, Textures and Places365, averaged over sources.

- **Primary metric:** `avg_fpr95` (lower is better)
- **Secondary metrics:** `avg_auroc`, `avg_aupr_in` (higher is better); `avg_fpr90`,
  `detection_error` (lower is better)
- **Constraint metric:** `storage_ratio_vs_knn` (lower is better; above 0.5 the run fails)
- **Run:** `bash scripts/evaluate_train.sh` (visible validation set) and
  `bash scripts/evaluate_test.sh` (hidden test, no arguments, scores every
  `outputs/<name>/detector/` on disk)

Paper reference (Table 7, standard training, averaged over the same five sources on their full
sets): KNN 30.77 / 94.15 and the paper's random-feature variant 27.34 / 94.95
(avg FPR95 / AUROC).

## Secondary: cifar10_resnet18_near_ood (weight 0.3)

Near-OOD detection with the same detector run: the same 5,000 held-out CIFAR-10 test images vs
the 10,000 CIFAR-100 test images (hidden), or vs 5,000 CIFAR-100 training images (visible).

- **Primary metric:** `avg_fpr95` (lower is better)
- **Secondary metrics:** `avg_auroc`, `avg_aupr_in` (higher is better); `avg_fpr90`,
  `detection_error` (lower is better)
- **Constraint:** no separate storage metric; the storage cap from the primary experiment
  applies, and a failed run is failed in both experiments.

The paper reports no number for this target; `scoring/reference.json` records the gym's own
hidden-test measurement of the reference (avg FPR95 56.06, AUROC 88.74) and marks it as such.

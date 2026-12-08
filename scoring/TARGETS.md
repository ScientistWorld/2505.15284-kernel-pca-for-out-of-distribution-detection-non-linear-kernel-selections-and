# Evaluation Targets

## Primary: cifar10_resnet18_ood_detection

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

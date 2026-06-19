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

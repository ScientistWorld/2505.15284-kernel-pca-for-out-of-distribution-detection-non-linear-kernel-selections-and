# Progress

## What Works

- Paper analysis completed for the core KPCA OoD detection method.
- Official implementation cloned into `method/ood-kpca-extension/` for reference.
- Local reproducible CIFAR10/CIFAR100 pipeline implemented with the paper's Cosine-Gaussian KPCA RFF and energy-selected Nyström computations.
- Evaluation is separated from the method and reads score artifacts only, including a storage-ratio constraint against KNN.
- Continuation audit verified that the method code implements the paper's actual feature-space KPCA procedure rather than a surrogate model.

## Results

Job `992e240a-245` trained the CIFAR backbone for 12 epochs and executed the paper method. The classifier reached 87.25% CIFAR10 test accuracy. Partial KPCA scores on CIFAR100 were:

- KPCA RFF: 80.84 FPR95, 75.38 AUROC
- KPCA Nyström: 73.83 FPR95, 79.11 AUROC

The job failed before scoring baselines because `baseline/run_cifar_baselines.py` was invoked as a file and could not import the repo-level `method` package. That import-path bug is fixed; the next job scores PCA/KNN baselines and rewrites `scoring/scores.json`.

## Remaining

- Run the baseline/evaluation follow-up job and inspect `scoring/scores.json`.
- If the proposed variants do not beat PCA/KNN, tune the scaled CIFAR hyperparameters or increase training epochs.
- Inspect the storage-ratio constraint alongside FPR95/AUROC.

## Issues

- The paper's headline ImageNet benchmark requires several large OoD datasets not present in the workspace. The first reproduction uses a smaller public CIFAR protocol to preserve the method while fitting the budget.
- Fixed during continuation audit: the initial evaluator ignored stored detector-state sizes, so the scoring target lacked the paper's memory-efficiency constraint. `storage_ratio_vs_knn` is now computed from artifacts.
- Fixed after job `992e240a-245`: baseline script now runs as a module and uses a chunked deterministic KNN implementation.

## Deviations from Paper

- Paper primary setting: ImageNet-1K in-distribution with iNaturalist, SUN, Places, and Textures OoD datasets. Initial reproduction: CIFAR10 in-distribution with CIFAR100 test as a public near-OoD substitute. The algorithm is unchanged; only dataset scale is reduced.
- Paper CIFAR appendix averages over SVHN, LSUN, iSUN, Textures, and Places365 with released ResNet18 checkpoints. Initial reproduction trains a compact ResNet-style CIFAR classifier locally and uses CIFAR100 as the first OoD set to avoid extra large downloads before the first job.

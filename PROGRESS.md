# Progress

## What Works

- Paper analysis completed for the core KPCA OoD detection method.
- Official implementation cloned into `method/ood-kpca-extension/` for reference.
- Local reproducible CIFAR10/CIFAR100 pipeline implemented with the paper's Cosine-Gaussian KPCA RFF and energy-selected Nyström computations.
- Evaluation is separated from the method and reads score artifacts only.

## Results

No cluster results yet. The first submitted job will train the CIFAR backbone, run KPCA RFF/Nyström and PCA/KNN baselines, and write `scoring/scores.json`.

## Remaining

- Run the first GPU job and inspect `scoring/scores.json`.
- If the proposed variants do not beat trivial or linear baselines, tune the scaled CIFAR hyperparameters or increase training epochs.
- Add storage/efficiency constraint scoring after the primary detection run is stable.

## Issues

- The paper's headline ImageNet benchmark requires several large OoD datasets not present in the workspace. The first reproduction uses a smaller public CIFAR protocol to preserve the method while fitting the budget.

## Deviations from Paper

- Paper primary setting: ImageNet-1K in-distribution with iNaturalist, SUN, Places, and Textures OoD datasets. Initial reproduction: CIFAR10 in-distribution with CIFAR100 test as a public near-OoD substitute. The algorithm is unchanged; only dataset scale is reduced.
- Paper CIFAR appendix averages over SVHN, LSUN, iSUN, Textures, and Places365 with released ResNet18 checkpoints. Initial reproduction trains a compact ResNet-style CIFAR classifier locally and uses CIFAR100 as the first OoD set to avoid extra large downloads before the first job.

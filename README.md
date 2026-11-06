# Kernel PCA for Out-of-Distribution Detection: Non-Linear Kernel Selections and Approximations

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.15284"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.15284-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.15284](https://arxiv.org/abs/2505.15284) |
|:---|:---|
| **Domain** | Computer Vision / Out-of-Distribution Detection |
| **TL;DR** | The paper detects OoD images by fitting PCA in an explicit Cosine-Gaussian kernel feature space and scoring reconstruction error. |

## Summary

The paper studies post-hoc OoD detection for image classifiers. It argues that in-distribution and OoD disparities are better exposed in a non-linear subspace than in the raw feature space. The proposed detector normalizes penultimate features, applies a Gaussian-kernel approximation through RFF or energy-selected Nyström mappings, then uses PCA reconstruction error as the OoD score. Experiments report improved FPR95 and AUROC over feature-distance and logit baselines on ImageNet and CIFAR settings, with much smaller inference storage than KNN.

## Problem

Given a classifier trained only on in-distribution images, decide at test time whether an input image belongs to the training distribution or comes from a different visual distribution. The detector should use the trained model's responses without requiring labeled out-of-distribution examples during fitting.

## The paper's method

The paper proposes an OoD detector that models in-distribution neural features with a non-linear feature subspace and uses reconstruction error in that subspace as the detection signal.

## Key results of the paper

- On ImageNet/ResNet50 standard training, the paper reports 38.15 average FPR95 and 91.02 AUROC for KPCA-Nyström versus 53.97/85.01 for KNN.
- On CIFAR10/ResNet18 standard training, the paper reports 25.73 average FPR95 and 95.25 AUROC for KPCA-Nyström versus 30.77/94.15 for KNN.
- The ImageNet complexity table reports fewer than 100 MiB of detector storage for KPCA variants compared with about 20 GiB for KNN.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-terra-xhigh` | +185.8 |
| `gpt-5.6-sol-xhigh` | +135.1 |
| `gpt-5.5-xhigh` | -40.1 |
| `gpt-5.6-luna-xhigh` | -469.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2505.15284 --mode innovate --agent claude-code
sw evaluate 2505.15284
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).


# Research Direction

## Research Problem

Improve post-hoc OOD detection from the features of an already trained image classifier: given
only in-distribution training features (and the classifier's logits), build a compact detector
that gives held-out in-distribution images clearly higher scores than images from other visual
distributions.

## Core Contribution

The relevant contribution area is modelling the in-distribution feature distribution for OOD
detection: how the in-distribution structure is represented, approximated, regularised and
turned into a per-input score, at a storage cost well below keeping the whole training feature
bank.

## Approach Scope

In scope: feature transformations and normalisation, kernels and explicit feature maps, subspace
or manifold models, landmark / prototype selection, dimensionality selection, score design and
fusion with logit-based signals, post-hoc activation shaping, and state compression.

## Out of Bounds

- Training on OOD images (outlier exposure, supervised OOD classifiers), including the visible
  validation OOD images.
- Memorising evaluation-style images (CIFAR-10 test, OOD benchmark datasets) in the detector.
- Transductive or batch-dependent scoring.
- Changing or fine-tuning the backbone.

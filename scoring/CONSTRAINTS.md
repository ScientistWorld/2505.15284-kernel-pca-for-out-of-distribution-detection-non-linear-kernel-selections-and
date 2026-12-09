# Scientist Constraints

## Model

The backbone is fixed: the released standard cross-entropy CIFAR-10 ResNet-18 (see
`data/backbone.py`). Detectors consume its 512-d penultimate features and its logits; they do not
retrain, fine-tune or replace the backbone. The question is post-hoc OOD scoring.

## Data

- Detector state (parameters, statistics, banks, projections, thresholds) is fitted on the
  CIFAR-10 **training** fit set only.
- The visible validation set (`data/val_features.npz`) may be used to compare methods and pick a
  small number of hyperparameters. Its OOD images must not be used to fit detector parameters
  (no supervised or outlier-exposure training on OOD images).
- Detector state must not contain anything derived from CIFAR-10 **test** images or from images
  of OOD benchmark datasets (SVHN, LSUN, iSUN, Textures/DTD, Places365, TinyImageNet, CIFAR-100
  train or test, ...): no
  memorised features, hashes or nearest-neighbour banks of evaluation-style images, and no
  classifiers trained on them.
- No transductive scoring: a score depends on one input and the shipped state only. The
  evaluator enforces this (lock-step chunks, two passes in different orders and chunk sizes).

## Evaluation

- A method is a folder `outputs/<name>/detector/` scored by `scripts/evaluate_train.sh`
  (visible) and `scripts/evaluate_test.sh` (hidden). Do not edit `eval/` or write score files.
- The detector may read only its own folder while scoring; it may not start subprocesses,
  open sockets, or escape the sandbox by any other route.
- Storage is the measured size of the detector folder; above 0.5 x the full KNN bank the run
  fails. Smaller is better, so state should be compact.

## Compliance Checklist

- [ ] Detector state fitted on CIFAR-10 training features only
- [ ] Visible OOD images used for evaluation / hyperparameter choice only, not for fitting
- [ ] No CIFAR-10 test or OOD benchmark images (or anything derived from them) in the detector
- [ ] Scores depend on one input at a time; no batch statistics
- [ ] Backbone unchanged; detector folder below the storage cap

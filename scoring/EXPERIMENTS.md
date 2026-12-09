# Experiment Overview

## cifar10_resnet18_ood_detection

Establishes whether a post-hoc detector, fitted only on the in-distribution training features of
a fixed, publicly released CIFAR-10 classifier, separates unseen CIFAR-10 test images from images
of other visual distributions, and how much detector state it needs to do so.

- **Separation (benefit):** false positive rate on OOD images at 95% (and 90%) in-distribution
  acceptance, AUROC, AUPR with in-distribution as positive, and the best balanced detection
  error. Each is computed per OOD source and averaged over the five sources of the standard
  CIFAR-10 OOD suite (digits, two scene datasets, textures, places), so a detector has to work on
  near-texture, scene and digit shifts at once.
- **Efficiency (constraint):** the measured size of the detector folder relative to keeping the
  whole training feature bank. A detector above half the bank fails outright; below that,
  smaller is better. This keeps "store everything and search it" from passing as an improvement.

The hidden test uses CIFAR-10 test images and OOD sources the method never sees (the visible
validation set uses the other half of CIFAR-10 test and different, also far-OOD, sources), and
it runs the submitted detector itself, one input chunk at a time, so the score measures
generalisation of a per-input detector rather than tuning to known samples.

## cifar10_resnet18_near_ood

Establishes whether the same detector, from the same run, also separates CIFAR-10 test images
from CIFAR-100 images: natural photographs of the same size, style and collection process but
of 100 other object classes. This is the semantically closest shift in the suite and much
harder than the far-OOD sources; it checks that a detector recognises the *classes* of the
training distribution, not only its low-level image statistics.

- **Separation (benefit):** the same five separation metrics as above, on a single OOD source
  (the hidden test uses all 10,000 CIFAR-100 test images; the visible set uses 5,000 CIFAR-100
  training images).
- **Efficiency:** not scored again here (it is scored once, above), but the storage cap still
  applies, and a run that fails fails in both experiments.

It carries less weight (0.3) than the far-OOD experiment (0.7), which is the paper's own
benchmark; a change that helps near-OOD by giving up far-OOD separation does not pay off.

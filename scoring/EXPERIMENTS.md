# Experiment Overview

## cifar10_svhn_standard_ood_detection

Tests whether a detector fitted from CIFAR10 in-distribution training features assigns lower in-distribution confidence to SVHN test images than to CIFAR10 test images. SVHN is one of the public OOD datasets included in the paper's CIFAR10 evaluation suite, so this is the minimum benchmark for the central OOD-separation claim.

The experiment also checks the paper's efficiency constraint by scoring inference-state storage relative to KNN. Competitive methods should improve or preserve OoD separation without storing the full in-distribution training feature set.

The packaged score and train/test split include a compact detector and the KNN baseline. This setting is the primary benchmark because it checks both OOD separation and detector-state efficiency on a public shift where the current baseline leaves room for improvement.

Other OOD families from the paper can be added later as separate experiments once their reproduced values pass the same consistency checks against the paper-reported scale.

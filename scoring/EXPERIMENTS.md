# Experiment Overview

## cifar10_svhn_standard_ood_detection

Tests whether a detector fitted from CIFAR10 in-distribution training features assigns lower in-distribution confidence to SVHN test images than to CIFAR10 test images. SVHN is one of the public OOD datasets included in the paper's CIFAR10 evaluation suite, so this is the minimum benchmark for the central OOD-separation claim.

The experiment also checks the paper's efficiency constraint by scoring inference-state storage relative to KNN. Competitive methods should improve or preserve OoD separation without storing the full in-distribution training feature set.

The packaged score reports the reproduced KPCA-RFF path, the Nyström KPCA path, and the KNN baseline. RFF supports the core claim on this setting; Nyström is retained as an honest measured variant and underperforms KNN in the final strong-backbone run.

## cifar10_textures_standard_ood_detection

Tests the same CIFAR10 in-distribution detector against the Describable Textures Dataset resized to CIFAR resolution. Textures is another public OOD family from the paper's CIFAR evaluation suite, so it checks whether the reproduced result generalizes beyond SVHN.

The experiment keeps the same storage-efficiency constraint as the SVHN setting. A method should improve OOD separation while retaining substantially less detector state than KNN.

The current Textures/DTD result is included as an honest negative extension: both KPCA variants keep the storage benefit but do not beat KNN on the detection metrics in this scaled reproduction.

# Experiment Overview

## cifar10_cifar100_standard_ood_detection

Tests whether a detector fitted from CIFAR10 in-distribution training features assigns lower in-distribution confidence to CIFAR100 test images than to CIFAR10 test images. This is a compact public-data version of the paper's CIFAR10 OoD detection setting and is intended to establish whether the central OoD separation effect appears under a near-distribution visual shift.

The experiment also checks the paper's efficiency constraint by scoring inference-state storage relative to KNN. Competitive methods should improve or preserve OoD separation without storing the full in-distribution training feature set.

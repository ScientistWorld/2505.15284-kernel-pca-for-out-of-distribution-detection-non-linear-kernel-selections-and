"""Loaders for the shipped feature sets (no method dependence).

fit set:        CIFAR-10 training images -> data/downloads/features/cifar10_train.npz
                (built by `python -m data.build_train_features`).
validation set: data/val_features.npz (committed). Half of the CIFAR-10 test set as
                in-distribution, plus OOD validation images whose sources are listed in
                its `group_names`. The hidden test uses the other half of CIFAR-10 test
                and *different* OOD sources.

All features are float16-rounded penultimate activations of the frozen backbone
(data/backbone.py); logits = fc(features).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FIT_PATH = Path("data/downloads/features/cifar10_train.npz")
VAL_PATH = Path("data/val_features.npz")


def load_fit_set(path: str | Path = FIT_PATH) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m data.build_train_features` first")
    with np.load(path) as data:
        return {
            "features": data["features"].astype(np.float32),
            "logits": data["logits"].astype(np.float32),
            "labels": data["labels"],
            "fc_weight": data["fc_weight"].astype(np.float32),
            "fc_bias": data["fc_bias"].astype(np.float32),
        }


def load_val_set(path: str | Path = VAL_PATH) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}

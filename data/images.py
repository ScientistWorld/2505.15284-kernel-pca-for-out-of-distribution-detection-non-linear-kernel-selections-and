"""Image loaders that return uint8 NHWC 32x32 arrays (no method dependence)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from PIL import Image


def _unpickle(path: Path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_cifar10_batches(root: str | Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    root = Path(root)
    data, labels = [], []
    for name in names:
        batch = _unpickle(root / name)
        data.append(np.asarray(batch["data"], dtype=np.uint8))
        labels.extend(batch["labels"])
    images = np.concatenate(data).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(images), np.asarray(labels, dtype=np.int64)


def load_cifar10_train(root: str | Path = "data/downloads/cifar-10-batches-py") -> tuple[np.ndarray, np.ndarray]:
    return load_cifar10_batches(root, [f"data_batch_{i}" for i in range(1, 6)])


def load_cifar100_split(root: str | Path, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    batch = _unpickle(Path(root) / split)
    images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(images), np.asarray(batch["fine_labels"], dtype=np.int64)


def load_svhn_mat(path: str | Path) -> np.ndarray:
    from scipy.io import loadmat

    mat = loadmat(str(path))
    return np.ascontiguousarray(mat["X"].transpose(3, 0, 1, 2).astype(np.uint8))


def load_image_files(paths: list[Path]) -> np.ndarray:
    """Squash-resize every image to 32x32 with PIL bilinear (torchvision Resize((32, 32)) on PIL)."""
    out = np.empty((len(paths), 32, 32, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (32, 32):
                image = image.resize((32, 32), Image.BILINEAR)
            out[i] = np.asarray(image, dtype=np.uint8)
    return out


def list_images(root: str | Path, patterns: tuple[str, ...] = ("*.jpg", "*.jpeg", "*.png")) -> list[Path]:
    root = Path(root)
    files: list[Path] = []
    for pattern in patterns:
        files.extend(root.rglob(pattern))
    return sorted(files)

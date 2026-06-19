import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset


CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR10_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def _load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_cifar10(root: str | Path, train: bool = True):
    root = Path(root)
    if train:
        arrays, labels = [], []
        for idx in range(1, 6):
            batch = _load_pickle(root / f"data_batch_{idx}")
            arrays.append(batch["data"])
            labels.extend(batch["labels"])
        data = np.concatenate(arrays, axis=0)
    else:
        batch = _load_pickle(root / "test_batch")
        data = batch["data"]
        labels = batch["labels"]
    images = data.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    return images, np.asarray(labels, dtype=np.int64)


def load_cifar100(root: str | Path, train: bool = False):
    root = Path(root)
    batch = _load_pickle(root / ("train" if train else "test"))
    data = batch["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    labels = np.asarray(batch["fine_labels"], dtype=np.int64)
    return data, labels


def load_svhn(root: str | Path):
    root = Path(root)
    mat = loadmat(root / "test_32x32.mat")
    images = mat["X"].transpose(3, 2, 0, 1).astype(np.float32) / 255.0
    labels = mat["y"].reshape(-1).astype(np.int64)
    labels[labels == 10] = 0
    return images, labels


def load_dtd(root: str | Path):
    root = Path(root)
    image_root = root / "images"
    paths = sorted(image_root.glob("*/*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no DTD images found under {image_root}")
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((32, 32), Image.BILINEAR)
            arrays.append(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    labels = np.zeros(len(arrays), dtype=np.int64)
    return np.stack(arrays, axis=0), labels


class CifarArrayDataset(Dataset):
    def __init__(self, images, labels, train: bool = False, max_samples: int | None = None, seed: int = 0):
        if max_samples is not None and max_samples < len(images):
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(images), size=max_samples, replace=False)
            images = images[indices]
            labels = labels[indices]
        self.images = images
        self.labels = labels
        self.train = train
        self.mean = torch.tensor(CIFAR10_MEAN[:, None, None])
        self.std = torch.tensor(CIFAR10_STD[:, None, None])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index])
        if self.train:
            padded = torch.nn.functional.pad(image, (4, 4, 4, 4), mode="reflect")
            top = torch.randint(0, 9, ()).item()
            left = torch.randint(0, 9, ()).item()
            image = padded[:, top : top + 32, left : left + 32]
            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=(2,))
        image = (image - self.mean) / self.std
        return image, int(self.labels[index])

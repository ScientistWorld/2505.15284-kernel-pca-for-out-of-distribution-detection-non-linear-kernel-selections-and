"""Linear PCA reconstruction error on raw penultimate features (paper Sec. 2.2, Eq. 3)."""
import os

import numpy as np


class PCA:
    def __init__(self, mean, components):
        self.mean = mean.astype(np.float64)
        self.components = components.astype(np.float64)

    def score(self, features, logits):
        c = np.asarray(features, dtype=np.float64) - self.mean
        return -np.linalg.norm(c - (c @ self.components) @ self.components.T, axis=1)


def load(state_dir):
    with np.load(os.path.join(state_dir, "state.npz")) as s:
        return PCA(s["mean"], s["components"])

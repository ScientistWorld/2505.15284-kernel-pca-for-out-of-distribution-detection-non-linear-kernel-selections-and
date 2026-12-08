"""Deep nearest neighbours (Sun et al., 2022): S = -(k-th smallest L2 distance) between the
L2-normalised test feature and the L2-normalised training feature bank (k = 50).
The full training bank is the detector state (bank.npy)."""
import os

import numpy as np


class KNN:
    def __init__(self, bank, k):
        self.bank = bank.astype(np.float32)
        self.k = int(k)

    def score(self, features, logits):
        q = np.asarray(features, dtype=np.float32)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-10)
        sims = q @ self.bank.T
        kth = np.partition(-sims, self.k - 1, axis=1)[:, self.k - 1]
        return -np.sqrt(np.maximum(2.0 + 2.0 * kth, 0.0))


def load(state_dir):
    bank = np.load(os.path.join(state_dir, "bank.npy"))
    k = int(open(os.path.join(state_dir, "k.txt")).read().strip())
    return KNN(bank, k)

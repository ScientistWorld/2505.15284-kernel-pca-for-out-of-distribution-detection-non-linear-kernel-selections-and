"""Energy score (Liu et al., 2020): S = T * logsumexp(logits / T), T = 1. No detector state."""
import numpy as np


class Energy:
    def score(self, features, logits):
        z = np.asarray(logits, dtype=np.float64)
        top = z.max(axis=1, keepdims=True)
        return top[:, 0] + np.log(np.exp(z - top).sum(axis=1))


def load(state_dir):
    return Energy()

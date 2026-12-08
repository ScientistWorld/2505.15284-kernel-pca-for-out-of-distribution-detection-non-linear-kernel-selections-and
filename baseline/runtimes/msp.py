"""Maximum softmax probability (Hendrycks & Gimpel, 2017). No detector state."""
import numpy as np


class MSP:
    def score(self, features, logits):
        z = np.asarray(logits, dtype=np.float64)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return (p / p.sum(axis=1, keepdims=True)).max(axis=1)


def load(state_dir):
    return MSP()

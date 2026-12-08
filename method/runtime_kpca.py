"""Self-contained KPCA detector runtime (copied to outputs/<name>/detector/detector.py).

Implements the inference phase of Algorithm 1 of "Kernel PCA for Out-of-Distribution
Detection: Non-Linear Kernel Selections and Approximations": map a feature z with
Phi(z) = phi_approx(phi_cos(z)), centre with the in-distribution mean, and score
S = -|| U_q U_q^T (Phi - mu) - (Phi - mu) ||_2 (negative reconstruction error).

kind = "rff":      phi_rff(z) = sqrt(2/M) cos(z omega^T + u)               (Section 4.1)
kind = "nystrom":  phi_nys(z) = K(z, landmarks) N^T, N = U S^-1/2 V          (Section 4.2)
kind = "cosine":   Phi(z) = z/||z||   (cosine kernel only, ablation)
kind = "linear":   Phi(z) = z         (plain PCA, ablation)
normalize = 0 skips phi_cos (ablation). Optional ReAct fusion (Section 5.2.3, Table 3):
clip features at react_threshold before everything, and fuse the reconstruction error e
with the energy of the clipped features: (1 - e) * E for rff, E / e for nystrom.
State arrays live in state.npz next to this file; nothing else is read.
"""
import os

import numpy as np


class KPCADetector:
    def __init__(self, state):
        self.kind = str(state["kind"])
        self.normalize = bool(int(state["normalize"])) if "normalize" in state else True
        self.mean = state["mean"].astype(np.float64)
        self.components = state["components"].astype(np.float64)
        if self.kind == "rff":
            self.omega = state["omega"].astype(np.float64)
            self.phase = state["phase"].astype(np.float64)
        elif self.kind == "nystrom":
            self.basis = state["basis"].astype(np.float64)
            self.normalization = state["normalization"].astype(np.float64)
            self.gamma = float(state["gamma"])
            self.basis_sq = np.sum(self.basis * self.basis, axis=1)
        self.react = float(state["react_threshold"]) if "react_threshold" in state else None
        if self.react is not None:
            self.fc_weight = state["fc_weight"].astype(np.float64)
            self.fc_bias = state["fc_bias"].astype(np.float64)

    def _prepare(self, features):
        z = np.asarray(features, dtype=np.float64)
        if self.react is not None:
            z = np.minimum(z, self.react)
        return z

    def transform(self, z):
        if self.normalize and self.kind != "linear":
            z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-10)
        if self.kind == "rff":
            return np.sqrt(2.0 / self.omega.shape[0]) * np.cos(z @ self.omega.T + self.phase[None, :])
        if self.kind == "nystrom":
            sq = np.sum(z * z, axis=1, keepdims=True) + self.basis_sq[None, :] - 2.0 * (z @ self.basis.T)
            return np.exp(-self.gamma * np.maximum(sq, 0.0)) @ self.normalization.T
        return z

    def reconstruction_error(self, features):
        centered = self.transform(self._prepare(features)) - self.mean
        recon = (centered @ self.components) @ self.components.T
        return np.linalg.norm(centered - recon, axis=1)

    def score(self, features, logits):
        error = self.reconstruction_error(features)
        if self.react is None:
            return -error
        clipped = self._prepare(features)
        logit = clipped @ self.fc_weight.T + self.fc_bias
        top = logit.max(axis=1, keepdims=True)
        energy = top[:, 0] + np.log(np.exp(logit - top).sum(axis=1))
        if self.kind == "nystrom":
            return energy / np.maximum(error, 1e-12)
        return (1.0 - error) * energy


def load(state_dir):
    with np.load(os.path.join(state_dir, "state.npz")) as data:
        return KPCADetector({key: data[key] for key in data.files})

"""Learning phase of the paper's Cosine-Gaussian KPCA OOD detector (Algorithm 1).

fit_rff:      Phi = phi_rff(phi_cos(z)), omega ~ N(0, 2*gamma*I), u ~ U(0, 2pi)        (Sec. 4.1)
fit_nystrom:  Phi = phi_nys(phi_cos(z)) with the M lowest-energy training samples as
              landmarks, E(z) = T*logsumexp(f(z)/T), T = 1                              (Sec. 4.2)
Then PCA in Phi-space: mu = mean Phi(z_i), Sigma = sum (Phi - mu)(Phi - mu)^T, U_q = top-q
eigenvectors with q the smallest number of components whose eigenvalues reach the
explained-variance ratio (as in the official code). Scoring is in runtime_kpca.py.

Everything is fitted on CIFAR-10 *training* features only. export_detector() writes a
self-contained detector folder (runtime + state.npz) that the evaluators load.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

RUNTIME = Path(__file__).with_name("runtime_kpca.py")


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


def energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / temperature
    top = scaled.max(axis=1, keepdims=True)
    return temperature * (top[:, 0] + np.log(np.exp(scaled - top).sum(axis=1)))


def select_q(eigvals_desc: np.ndarray, ratio: float) -> int:
    cumulative = np.cumsum(eigvals_desc) / max(float(eigvals_desc.sum()), 1e-300)
    q = int(np.searchsorted(cumulative, ratio) + 1)
    return max(1, min(q, len(eigvals_desc) - 1))


def fit_subspace(map_fn, features: np.ndarray, ratio: float, chunk: int = 5000):
    """Mean and top-q eigenvectors of the covariance of map_fn(features), accumulated in chunks."""
    total, outer, n = None, None, 0
    for start in range(0, len(features), chunk):
        mapped = map_fn(features[start : start + chunk]).astype(np.float64)
        if total is None:
            total = np.zeros(mapped.shape[1])
            outer = np.zeros((mapped.shape[1], mapped.shape[1]))
        total += mapped.sum(axis=0)
        outer += mapped.T @ mapped
        n += len(mapped)
    mean = total / n
    cov = outer - n * np.outer(mean, mean)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = np.maximum(eigvals[order], 0.0), eigvecs[:, order]
    q = select_q(eigvals, ratio)
    return mean, eigvecs[:, :q], q


def fit_rff(features, gamma: float, num_features: int, ratio: float, seed: int, normalize_input: bool = True,
            react_threshold: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    dim = features.shape[1]
    omega = np.sqrt(2.0 * gamma) * rng.standard_normal((num_features, dim))
    phase = 2.0 * np.pi * rng.random(num_features)

    def mapping(z):
        z = z.astype(np.float64)
        if react_threshold is not None:
            z = np.minimum(z, react_threshold)
        if normalize_input:
            z = normalize(z)
        return np.sqrt(2.0 / num_features) * np.cos(z @ omega.T + phase[None, :])

    mean, components, q = fit_subspace(mapping, features, ratio)
    state = {"kind": "rff", "normalize": int(normalize_input), "omega": omega, "phase": phase,
             "mean": mean, "components": components}
    if react_threshold is not None:
        state["react_threshold"] = np.float64(react_threshold)
    return {"state": state, "q": q}


def rbf(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    sq = np.sum(a * a, axis=1, keepdims=True) + np.sum(b * b, axis=1)[None, :] - 2.0 * (a @ b.T)
    return np.exp(-gamma * np.maximum(sq, 0.0))


def fit_nystrom(features, logits, gamma: float, num_landmarks: int, ratio: float, landmarks: str = "low_energy",
                seed: int = 0, react_threshold: float | None = None) -> dict:
    z_all = features.astype(np.float64)
    if react_threshold is not None:
        z_all = np.minimum(z_all, react_threshold)
    z_all = normalize(z_all)
    if landmarks == "low_energy":  # smallest-M energies: the paper's "support landmarks"
        idx = np.argsort(energy(logits))[:num_landmarks]
    elif landmarks == "high_energy":
        idx = np.argsort(energy(logits))[::-1][:num_landmarks]
    elif landmarks == "uniform":
        idx = np.sort(np.random.default_rng(seed).choice(len(z_all), size=num_landmarks, replace=False))
    else:
        raise ValueError(landmarks)
    basis = z_all[idx]
    u, s, vt = np.linalg.svd(rbf(basis, basis, gamma))
    s = np.maximum(s, 1e-12)
    normalization = (u / np.sqrt(s)) @ vt

    def mapping(z):
        z = z.astype(np.float64)
        if react_threshold is not None:
            z = np.minimum(z, react_threshold)
        return rbf(normalize(z), basis, gamma) @ normalization.T

    mean, components, q = fit_subspace(mapping, features, ratio)
    state = {"kind": "nystrom", "normalize": 1, "basis": basis, "normalization": normalization,
             "gamma": np.float64(gamma), "mean": mean, "components": components}
    if react_threshold is not None:
        state["react_threshold"] = np.float64(react_threshold)
    return {"state": state, "q": q}


def fit_linear(features, ratio: float, cosine: bool) -> dict:
    mapping = (lambda z: normalize(z.astype(np.float64))) if cosine else (lambda z: z.astype(np.float64))
    mean, components, q = fit_subspace(mapping, features, ratio)
    return {"state": {"kind": "cosine" if cosine else "linear", "normalize": int(cosine), "mean": mean,
                      "components": components}, "q": q}


def export_detector(fitted: dict, out_dir: str | Path, config: dict, fc: tuple[np.ndarray, np.ndarray] | None = None) -> Path:
    """Write outputs/<name>/detector/{detector.py, state.npz} and outputs/<name>/config.json."""
    out_dir = Path(out_dir)
    det = out_dir / "detector"
    if det.exists():
        shutil.rmtree(det)
    det.mkdir(parents=True)
    state = {}
    for key, value in fitted["state"].items():
        arr = np.asarray(value)
        state[key] = arr.astype(np.float32) if arr.dtype.kind == "f" and arr.ndim > 0 else arr
    if "react_threshold" in state and fc is not None:
        state["fc_weight"], state["fc_bias"] = fc[0].astype(np.float32), fc[1].astype(np.float32)
    np.savez(det / "state.npz", **state)
    shutil.copyfile(RUNTIME, det / "detector.py")
    (out_dir / "config.json").write_text(json.dumps({**config, "q": int(fitted["q"])}, indent=2, sort_keys=True))
    return det

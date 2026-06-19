from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd
from sklearn.kernel_approximation import pairwise_kernels


def normalize_features(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10))


def energy_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    maxv = scaled.max(axis=1, keepdims=True)
    return temperature * (maxv[:, 0] + np.log(np.exp(scaled - maxv).sum(axis=1)))


@dataclass
class PcaModel:
    mean: np.ndarray
    components: np.ndarray
    storage_mib: float

    def score(self, features: np.ndarray) -> np.ndarray:
        centered = features - self.mean
        recon = centered @ self.components @ self.components.T
        return -np.linalg.norm(centered - recon, axis=1)


def _fit_pca(mapped: np.ndarray, exp_var_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    mean = mapped.mean(axis=0)
    centered = mapped - mean
    u_full, singular_values, _ = svd(centered.T @ centered, full_matrices=False)
    cumulative = np.cumsum(singular_values) / np.maximum(singular_values.sum(), 1e-12)
    q = int(np.searchsorted(cumulative, exp_var_ratio) + 1)
    q = max(1, min(q, u_full.shape[1] - 1))
    return mean, u_full[:, :q]


def fit_linear_pca(train_features: np.ndarray, exp_var_ratio: float = 0.95) -> PcaModel:
    mean, components = _fit_pca(train_features, exp_var_ratio)
    storage = (mean.nbytes + components.nbytes) / (1024**2)
    return PcaModel(mean=mean, components=components, storage_mib=storage)


@dataclass
class RffKpca:
    omega: np.ndarray
    phase: np.ndarray
    mean: np.ndarray
    components: np.ndarray
    storage_mib: float

    def transform(self, features: np.ndarray) -> np.ndarray:
        normalized = normalize_features(features)
        return np.sqrt(2.0 / self.omega.shape[0]) * np.cos(normalized @ self.omega.T + self.phase[None, :])

    def score(self, features: np.ndarray) -> np.ndarray:
        mapped = self.transform(features)
        centered = mapped - self.mean
        recon = centered @ self.components @ self.components.T
        return -np.linalg.norm(centered - recon, axis=1)


def fit_rff_kpca(train_features: np.ndarray, gamma: float, num_features: int, exp_var_ratio: float, seed: int) -> RffKpca:
    rng = np.random.default_rng(seed)
    normalized = normalize_features(train_features)
    omega = np.sqrt(2.0 * gamma) * rng.normal(size=(num_features, normalized.shape[1])).astype(np.float32)
    phase = (2.0 * np.pi * rng.random(num_features)).astype(np.float32)
    mapped = np.sqrt(2.0 / num_features) * np.cos(normalized @ omega.T + phase[None, :])
    mean, components = _fit_pca(mapped.astype(np.float32), exp_var_ratio)
    storage = (omega.nbytes + phase.nbytes + mean.nbytes + components.nbytes) / (1024**2)
    return RffKpca(omega=omega, phase=phase, mean=mean, components=components, storage_mib=storage)


@dataclass
class NystromKpca:
    basis: np.ndarray
    normalization: np.ndarray
    gamma: float
    mean: np.ndarray
    components: np.ndarray
    storage_mib: float

    def transform(self, features: np.ndarray) -> np.ndarray:
        normalized = normalize_features(features)
        kernel = pairwise_kernels(normalized, self.basis, metric="rbf", filter_params=True, gamma=self.gamma)
        return kernel @ self.normalization.T

    def score(self, features: np.ndarray) -> np.ndarray:
        mapped = self.transform(features)
        centered = mapped - self.mean
        recon = centered @ self.components @ self.components.T
        return -np.linalg.norm(centered - recon, axis=1)


def fit_nystrom_kpca(
    train_features: np.ndarray,
    train_logits: np.ndarray,
    gamma: float,
    num_landmarks: int,
    exp_var_ratio: float,
) -> NystromKpca:
    normalized = normalize_features(train_features)
    # The paper's implementation selects the smallest Energy values as boundary landmarks.
    landmark_indices = np.argsort(energy_from_logits(train_logits))[:num_landmarks]
    basis = normalized[landmark_indices]
    basis_kernel = pairwise_kernels(basis, metric="rbf", filter_params=True, gamma=gamma)
    u, s, v = svd(basis_kernel, full_matrices=False)
    s = np.maximum(s, 1e-12)
    normalization = (u / np.sqrt(s)) @ v
    mapped = pairwise_kernels(normalized, basis, metric="rbf", filter_params=True, gamma=gamma) @ normalization.T
    mean, components = _fit_pca(mapped.astype(np.float32), exp_var_ratio)
    storage = (basis.nbytes + normalization.nbytes + mean.nbytes + components.nbytes) / (1024**2)
    return NystromKpca(
        basis=basis.astype(np.float32),
        normalization=normalization.astype(np.float32),
        gamma=gamma,
        mean=mean,
        components=components,
        storage_mib=storage,
    )

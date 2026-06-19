import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import svd


def normalize_features(features: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-10))


def pca_scores(train_features: np.ndarray, query_features: np.ndarray, exp_var_ratio: float) -> tuple[np.ndarray, float]:
    mean = train_features.mean(axis=0)
    centered = train_features - mean
    u_full, singular_values, _ = svd(centered.T @ centered, full_matrices=False)
    cumulative = np.cumsum(singular_values) / np.maximum(singular_values.sum(), 1e-12)
    q = int(np.searchsorted(cumulative, exp_var_ratio) + 1)
    q = max(1, min(q, u_full.shape[1] - 1))
    components = u_full[:, :q]
    query_centered = query_features - mean
    recon = query_centered @ components @ components.T
    scores = -np.linalg.norm(query_centered - recon, axis=1)
    storage_mib = (mean.nbytes + components.nbytes) / (1024**2)
    return scores, storage_mib


def knn_scores(train_features: np.ndarray, query_features: np.ndarray, k: int, chunk_size: int) -> np.ndarray:
    train_sq = np.sum(train_features * train_features, axis=1)
    kth = max(1, min(k, len(train_features))) - 1
    scores = []
    for start in range(0, len(query_features), chunk_size):
        query = query_features[start : start + chunk_size]
        query_sq = np.sum(query * query, axis=1, keepdims=True)
        distances = query_sq + train_sq[None, :] - 2.0 * (query @ train_features.T)
        distances = np.maximum(distances, 0.0)
        kth_distances = np.partition(distances, kth=kth, axis=1)[:, kth]
        scores.append(-np.sqrt(kth_distances))
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="outputs/cifar10_cifar100/feature_cache.npz")
    parser.add_argument("--method-scores", default="outputs/cifar10_cifar100/kpca_scores.npz")
    parser.add_argument("--output", default="outputs/cifar10_cifar100/baseline_scores.npz")
    parser.add_argument("--pca-var", type=float, default=0.95)
    parser.add_argument("--knn-k", type=int, default=50)
    parser.add_argument("--knn-chunk-size", type=int, default=512)
    args = parser.parse_args()

    # Reuse the same feature tensors cached by the method job if available; otherwise
    # recover them from the uncompressed fallback produced below.
    feature_path = Path(args.features)
    if not feature_path.exists():
        raise FileNotFoundError(f"missing feature cache: {feature_path}")
    data = np.load(feature_path)
    fit_features = data["fit_features"]
    in_features = data["in_features"]
    ood_features = data["ood_features"]

    in_pca, pca_storage = pca_scores(fit_features, in_features, exp_var_ratio=args.pca_var)
    ood_pca, _ = pca_scores(fit_features, ood_features, exp_var_ratio=args.pca_var)
    train_norm = normalize_features(fit_features)
    in_knn = knn_scores(train_norm, normalize_features(in_features), args.knn_k, args.knn_chunk_size)
    ood_knn = knn_scores(train_norm, normalize_features(ood_features), args.knn_k, args.knn_chunk_size)
    knn_storage = train_norm.nbytes / (1024**2)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        pca_in=in_pca,
        pca_ood=ood_pca,
        knn_in=in_knn,
        knn_ood=ood_knn,
        pca_storage_mib=np.array(pca_storage),
        knn_storage_mib=np.array(knn_storage),
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

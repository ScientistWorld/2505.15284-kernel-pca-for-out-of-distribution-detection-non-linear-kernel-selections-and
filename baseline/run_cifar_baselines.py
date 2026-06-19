import argparse
from pathlib import Path

import numpy as np

from method.kpca_detector import fit_linear_pca, normalize_features


def nearest_scores(train_features: np.ndarray, query_features: np.ndarray, chunk_size: int) -> np.ndarray:
    train_sq = np.sum(train_features * train_features, axis=1)
    scores = []
    for start in range(0, len(query_features), chunk_size):
        query = query_features[start : start + chunk_size]
        query_sq = np.sum(query * query, axis=1, keepdims=True)
        distances = query_sq + train_sq[None, :] - 2.0 * (query @ train_features.T)
        distances = np.maximum(distances, 0.0)
        scores.append(-np.sqrt(distances.min(axis=1)))
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="outputs/cifar10_cifar100/feature_cache.npz")
    parser.add_argument("--method-scores", default="outputs/cifar10_cifar100/kpca_scores.npz")
    parser.add_argument("--output", default="outputs/cifar10_cifar100/baseline_scores.npz")
    parser.add_argument("--pca-var", type=float, default=0.95)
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

    pca = fit_linear_pca(fit_features, exp_var_ratio=args.pca_var)
    train_norm = normalize_features(fit_features)
    in_knn = nearest_scores(train_norm, normalize_features(in_features), args.knn_chunk_size)
    ood_knn = nearest_scores(train_norm, normalize_features(ood_features), args.knn_chunk_size)
    knn_storage = train_norm.nbytes / (1024**2)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        pca_in=pca.score(in_features),
        pca_ood=pca.score(ood_features),
        knn_in=in_knn,
        knn_ood=ood_knn,
        pca_storage_mib=np.array(pca.storage_mib),
        knn_storage_mib=np.array(knn_storage),
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

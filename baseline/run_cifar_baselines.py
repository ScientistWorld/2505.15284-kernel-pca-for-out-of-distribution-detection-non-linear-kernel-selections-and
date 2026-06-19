import argparse
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from method.kpca_detector import fit_linear_pca, normalize_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="outputs/cifar10_cifar100/feature_cache.npz")
    parser.add_argument("--method-scores", default="outputs/cifar10_cifar100/kpca_scores.npz")
    parser.add_argument("--output", default="outputs/cifar10_cifar100/baseline_scores.npz")
    parser.add_argument("--pca-var", type=float, default=0.95)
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
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(train_norm)
    in_dist, _ = nn.kneighbors(normalize_features(in_features), return_distance=True)
    ood_dist, _ = nn.kneighbors(normalize_features(ood_features), return_distance=True)
    knn_storage = train_norm.nbytes / (1024**2)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        pca_in=pca.score(in_features),
        pca_ood=pca.score(ood_features),
        knn_in=-in_dist[:, 0],
        knn_ood=-ood_dist[:, 0],
        pca_storage_mib=np.array(pca.storage_mib),
        knn_storage_mib=np.array(knn_storage),
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

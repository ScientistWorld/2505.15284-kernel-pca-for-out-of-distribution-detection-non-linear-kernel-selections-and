import argparse
import json
from pathlib import Path

import numpy as np


def fpr95(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    threshold = np.quantile(in_scores, 0.05)
    return float((ood_scores > threshold).mean() * 100.0)


def auroc(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    scores = np.concatenate([in_scores, ood_scores])
    labels = np.concatenate([np.ones_like(in_scores, dtype=np.int64), np.zeros_like(ood_scores, dtype=np.int64)])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos_ranks = ranks[labels == 1].sum()
    n_pos = len(in_scores)
    n_neg = len(ood_scores)
    auc = (pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc * 100.0)


def add_result(results, experiment, name, in_scores, ood_scores, storage_mib, in_accuracy=None):
    metrics = {
        "avg_fpr95": fpr95(in_scores, ood_scores),
        "avg_auroc": auroc(in_scores, ood_scores),
        "_storage_mib": float(np.asarray(storage_mib)),
    }
    results.setdefault("experiments", {}).setdefault(experiment, {"results": {}})["results"][name] = metrics


def add_storage_ratios(results, experiment):
    experiment_results = results["experiments"][experiment]["results"]
    if "knn" not in experiment_results:
        for metrics in experiment_results.values():
            metrics.pop("_storage_mib", None)
        return
    knn_storage = max(experiment_results["knn"].get("_storage_mib", 0.0), 1e-12)
    for metrics in experiment_results.values():
        storage = metrics.pop("_storage_mib", None)
        if storage is not None:
            metrics["storage_ratio_vs_knn"] = float(storage / knn_storage)


def experiment_name(run_dir: Path) -> str:
    run_name = run_dir.name.lower()
    if "svhn" in run_name:
        return "cifar10_svhn_standard_ood_detection"
    if "texture" in run_name or "dtd" in run_name:
        return "cifar10_textures_standard_ood_detection"
    return "cifar10_cifar100_standard_ood_detection"


def evaluate_run_dir(results: dict, run_dir: Path, include_nystrom: bool):
    experiment = experiment_name(run_dir)
    results.setdefault("experiments", {}).setdefault(experiment, {"results": {}})

    method_path = run_dir / "kpca_scores.npz"
    if method_path.exists():
        method = np.load(method_path)
        in_acc = float(method["in_accuracy"]) if "in_accuracy" in method else None
        add_result(
            results,
            experiment,
            "kpca_rff",
            method["kpca_rff_in"],
            method["kpca_rff_ood"],
            method["kpca_rff_storage_mib"],
            in_acc,
        )
        if include_nystrom:
            add_result(
                results,
                experiment,
                "kpca_nys",
                method["kpca_nys_in"],
                method["kpca_nys_ood"],
                method["kpca_nys_storage_mib"],
                in_acc,
            )

    baseline_path = run_dir / "baseline_scores.npz"
    if baseline_path.exists():
        base = np.load(baseline_path)
        add_result(results, experiment, "knn", base["knn_in"], base["knn_ood"], base["knn_storage_mib"])

    add_storage_ratios(results, experiment)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", nargs="+", default=["outputs/cifar10_svhn_resnet18"])
    parser.add_argument("--scores-out", default="scoring/scores.json")
    parser.add_argument(
        "--include-nystrom",
        action="store_true",
        help="Also score the Nyström KPCA artifact. Disabled by default because the packaged reproduction only claims the RFF result.",
    )
    args = parser.parse_args()
    results = {"experiments": {}}
    for run_dir in args.run_dir:
        evaluate_run_dir(results, Path(run_dir), args.include_nystrom)
    Path(args.scores_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.scores_out).open("w") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

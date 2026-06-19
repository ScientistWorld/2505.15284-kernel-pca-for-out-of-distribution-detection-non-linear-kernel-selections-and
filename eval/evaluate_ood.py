import argparse
import json
from pathlib import Path

import numpy as np


REFERENCE_PATH = Path("scoring/reference.json")


def fpr_at_tpr(in_scores: np.ndarray, ood_scores: np.ndarray, tpr: float) -> float:
    threshold = np.quantile(in_scores, 1.0 - tpr / 100.0)
    return float((ood_scores > threshold).mean() * 100.0)


def fpr95(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    return fpr_at_tpr(in_scores, ood_scores, 95.0)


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


def aupr_in(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    scores = np.concatenate([in_scores, ood_scores])
    labels = np.concatenate([np.ones_like(in_scores, dtype=np.int64), np.zeros_like(ood_scores, dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    ranked_labels = labels[order]
    positives_seen = np.cumsum(ranked_labels)
    ranks = np.arange(1, len(ranked_labels) + 1)
    precision_at_rank = positives_seen / ranks
    return float((precision_at_rank * ranked_labels).sum() / max(ranked_labels.sum(), 1) * 100.0)


def detection_error(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    in_sorted = np.sort(np.asarray(in_scores, dtype=np.float64))
    ood_sorted = np.sort(np.asarray(ood_scores, dtype=np.float64))
    thresholds = np.unique(np.concatenate([np.array([-np.inf, np.inf]), in_sorted, ood_sorted]))
    fnr = np.searchsorted(in_sorted, thresholds, side="right") / max(len(in_sorted), 1)
    ood_accepted = len(ood_sorted) - np.searchsorted(ood_sorted, thresholds, side="right")
    fpr = ood_accepted / max(len(ood_sorted), 1)
    return float(np.min(0.5 * (fnr + fpr)) * 100.0)


def add_result(results, experiment, name, in_scores, ood_scores, storage_mib, in_accuracy=None):
    metrics = {
        "avg_fpr95": fpr95(in_scores, ood_scores),
        "avg_fpr90": fpr_at_tpr(in_scores, ood_scores, 90.0),
        "avg_auroc": auroc(in_scores, ood_scores),
        "avg_aupr_in": aupr_in(in_scores, ood_scores),
        "detection_error": detection_error(in_scores, ood_scores),
        "_storage_mib": float(np.asarray(storage_mib)),
    }
    results.setdefault("experiments", {}).setdefault(experiment, {"results": {}})["results"][name] = metrics


def add_storage_ratios(results, experiment, require_knn: bool):
    experiment_results = results["experiments"][experiment]["results"]
    if "knn" not in experiment_results:
        if require_knn:
            raise ValueError(
                f"Experiment '{experiment}' is missing knn scores, so storage_ratio_vs_knn cannot be computed."
            )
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


def methods_from_archive(archive_path: Path) -> dict[str, dict[str, np.ndarray]]:
    archive = np.load(archive_path)
    keys = set(archive.files)
    methods = {}
    for key in archive.files:
        if not key.endswith("_in"):
            continue
        name = key[: -len("_in")]
        ood_key = f"{name}_ood"
        storage_key = f"{name}_storage_mib"
        if ood_key not in keys or storage_key not in keys:
            continue
        methods[name] = {
            "in": archive[key],
            "ood": archive[ood_key],
            "storage_mib": archive[storage_key],
        }
    return methods


def load_reference_methods(path: Path) -> dict[str, set[str]] | None:
    if not path.exists():
        return None
    with path.open() as handle:
        reference = json.load(handle)
    allowed = {}
    for experiment, payload in reference.get("experiments", {}).items():
        methods = payload.get("results", {})
        if isinstance(methods, dict):
            allowed[experiment] = set(methods)
    return allowed


def evaluate_run_dir(
    results: dict,
    run_dir: Path,
    require_knn: bool,
    allowed_methods: dict[str, set[str]] | None,
):
    experiment = experiment_name(run_dir)
    if allowed_methods is not None and experiment not in allowed_methods:
        return
    results.setdefault("experiments", {}).setdefault(experiment, {"results": {}})
    allowed = allowed_methods.get(experiment) if allowed_methods else None

    for archive_path in sorted(run_dir.glob("*_scores.npz")):
        for name, arrays in methods_from_archive(archive_path).items():
            if allowed is not None and name not in allowed:
                continue
            add_result(
                results,
                experiment,
                name,
                arrays["in"],
                arrays["ood"],
                arrays["storage_mib"],
            )

    if not results["experiments"][experiment]["results"]:
        raise FileNotFoundError(f"No score arrays found in {run_dir}; expected *_scores.npz artifacts.")
    add_storage_ratios(results, experiment, require_knn=require_knn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", nargs="+", default=["outputs/cifar10_svhn_resnet18"])
    parser.add_argument("--scores-out", default="scoring/scores.json")
    parser.add_argument("--reference", default=str(REFERENCE_PATH))
    parser.add_argument(
        "--include-unreferenced-methods",
        action="store_true",
        help="Write every discovered artifact method, even if reference.json does not declare it.",
    )
    parser.add_argument(
        "--allow-missing-knn",
        action="store_true",
        help="Allow method-only artifacts that cannot report storage_ratio_vs_knn yet.",
    )
    args = parser.parse_args()
    allowed_methods = None
    if not args.include_unreferenced_methods:
        allowed_methods = load_reference_methods(Path(args.reference))
    results = {"experiments": {}}
    for run_dir in args.run_dir:
        evaluate_run_dir(
            results,
            Path(run_dir),
            require_knn=not args.allow_missing_knn,
            allowed_methods=allowed_methods,
        )
    if not results["experiments"]:
        raise FileNotFoundError("No referenced score artifacts found in the requested run directories.")
    Path(args.scores_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.scores_out).open("w") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

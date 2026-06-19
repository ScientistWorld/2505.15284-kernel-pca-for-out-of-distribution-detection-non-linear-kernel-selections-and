import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


REFERENCE_PATH = Path("scoring/reference.json")


def fpr95(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    return fpr_at_tpr(in_scores, ood_scores, 95.0)


def fpr_at_tpr(in_scores: np.ndarray, ood_scores: np.ndarray, tpr: float) -> float:
    threshold = np.quantile(in_scores, 1.0 - tpr / 100.0)
    return float((ood_scores > threshold).mean() * 100.0)


def auroc(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    scores = np.concatenate([in_scores, ood_scores])
    labels = np.concatenate(
        [np.ones_like(in_scores, dtype=np.int64), np.zeros_like(ood_scores, dtype=np.int64)]
    )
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
    labels = np.concatenate(
        [np.ones_like(in_scores, dtype=np.int64), np.zeros_like(ood_scores, dtype=np.int64)]
    )
    order = np.argsort(-scores, kind="mergesort")
    ranked_labels = labels[order]
    positives_seen = np.cumsum(ranked_labels)
    ranks = np.arange(1, len(ranked_labels) + 1)
    precision_at_rank = positives_seen / ranks
    return float((precision_at_rank * ranked_labels).sum() / max(ranked_labels.sum(), 1) * 100.0)


def detection_error(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    in_sorted = np.sort(np.asarray(in_scores, dtype=np.float64))
    ood_sorted = np.sort(np.asarray(ood_scores, dtype=np.float64))
    thresholds = np.concatenate(
        [
            np.array([-np.inf, np.inf]),
            in_sorted,
            ood_sorted,
        ]
    )
    unique_thresholds = np.unique(thresholds)
    fnr = np.searchsorted(in_sorted, unique_thresholds, side="right") / max(len(in_sorted), 1)
    ood_accepted = len(ood_sorted) - np.searchsorted(ood_sorted, unique_thresholds, side="right")
    fpr = ood_accepted / max(len(ood_sorted), 1)
    best = np.min(0.5 * (fnr + fpr))
    return float(best * 100.0)


def experiment_name(run_dir: Path) -> str:
    run_name = run_dir.name.lower()
    if "svhn" in run_name:
        return "cifar10_svhn_standard_ood_detection"
    if "texture" in run_name or "dtd" in run_name:
        return "cifar10_textures_standard_ood_detection"
    return "cifar10_cifar100_standard_ood_detection"


def known_experiments() -> set[str]:
    if not REFERENCE_PATH.exists():
        return set()
    with REFERENCE_PATH.open() as handle:
        reference = json.load(handle)
    return set(reference.get("experiments", {}))


def discover_run_dirs() -> list[Path]:
    experiments = known_experiments()
    run_dirs = []
    for run_dir in sorted(Path("outputs").glob("*")):
        if not run_dir.is_dir():
            continue
        if not any(path.name.endswith("_scores.npz") for path in run_dir.glob("*.npz")):
            continue
        experiment = experiment_name(run_dir)
        if experiments and experiment not in experiments:
            continue
        run_dirs.append(run_dir)
    return run_dirs


def split_indices(length: int, key: str) -> np.ndarray:
    if length < 2:
        raise ValueError(f"Need at least two scores to make a train/test split for {key}")
    seed = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")
    rng = np.random.default_rng(seed)
    order = rng.permutation(length)
    return np.sort(order[length // 2 :])


def sliced(scores: np.ndarray, key: str) -> np.ndarray:
    values = np.asarray(scores)
    return values[split_indices(len(values), key)]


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


def load_required_methods(path: Path) -> dict[str, set[str]] | None:
    if not path.exists():
        return None
    with path.open() as handle:
        train_scores = json.load(handle)
    required = {}
    for experiment, payload in train_scores.get("experiments", {}).items():
        required[experiment] = set(payload.get("results", {}))
    return required


def add_result(
    results: dict,
    experiment: str,
    name: str,
    in_scores: np.ndarray,
    ood_scores: np.ndarray,
    storage_mib: np.ndarray,
) -> None:
    metrics = {
        "avg_fpr95": fpr95(in_scores, ood_scores),
        "avg_fpr90": fpr_at_tpr(in_scores, ood_scores, 90.0),
        "avg_auroc": auroc(in_scores, ood_scores),
        "avg_aupr_in": aupr_in(in_scores, ood_scores),
        "detection_error": detection_error(in_scores, ood_scores),
        "_storage_mib": float(np.asarray(storage_mib)),
    }
    experiment_results = results.setdefault("experiments", {}).setdefault(experiment, {"results": {}})[
        "results"
    ]
    if name in experiment_results:
        raise ValueError(
            f"Duplicate method '{name}' for experiment '{experiment}'. "
            "Pass explicit run directories that contain one artifact per method name."
        )
    experiment_results[name] = metrics


def add_storage_ratios(results: dict, experiment: str) -> None:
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


def evaluate_run_dir(results: dict, run_dir: Path, required_methods: dict[str, set[str]] | None) -> None:
    experiment = experiment_name(run_dir)
    if required_methods is not None and experiment not in required_methods:
        return
    results.setdefault("experiments", {}).setdefault(experiment, {"results": {}})
    allowed = required_methods.get(experiment) if required_methods else None
    for archive_path in sorted(run_dir.glob("*_scores.npz")):
        for name, arrays in methods_from_archive(archive_path).items():
            if allowed is not None and name not in allowed:
                continue
            in_scores = sliced(arrays["in"], f"{run_dir}:in")
            ood_scores = sliced(arrays["ood"], f"{run_dir}:ood")
            add_result(results, experiment, name, in_scores, ood_scores, arrays["storage_mib"])
    add_storage_ratios(results, experiment)


def assert_required_scored(results: dict, required_methods: dict[str, set[str]] | None) -> None:
    if required_methods is None:
        return
    missing = {}
    for experiment, required in required_methods.items():
        scored = set(results.get("experiments", {}).get(experiment, {}).get("results", {}))
        absent = sorted(required - scored)
        if absent:
            missing[experiment] = absent
    if missing:
        raise ValueError(f"Test slice did not score every train-slice method: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", nargs="+")
    parser.add_argument("--scores-out", default="scoring/scores_test.json")
    parser.add_argument("--required-methods-from", default="scoring/scores_train.json")
    args = parser.parse_args()

    required_methods = load_required_methods(Path(args.required_methods_from))
    run_dirs = [Path(path) for path in args.run_dir] if args.run_dir else discover_run_dirs()
    if not run_dirs:
        raise FileNotFoundError(
            "No score artifacts found. Pass run directories, e.g. "
            "bash scripts/evaluate_test.sh outputs/cifar10_svhn_resnet18 outputs/cifar10_textures_resnet18"
        )

    results = {"_slice": "test", "experiments": {}}
    for run_dir in run_dirs:
        evaluate_run_dir(results, run_dir, required_methods)
    assert_required_scored(results, required_methods)

    output_path = Path(args.scores_out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

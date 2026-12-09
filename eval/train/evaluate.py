"""Train-side (visible validation) evaluator for post-hoc OOD detection on CIFAR-10 (frozen ResNet-18 features).

Every method lives in outputs/<method_name>/detector/ and must contain detector.py with
    load(state_dir: str) -> object with .score(features: float32[N,512], logits: float32[N,10]) -> float[N]
(higher score = more in-distribution). The evaluator, not the method, decides the inputs:

  * Inputs are data/val_features.npz (the visible validation set: 5,000 CIFAR-10 test images,
    3,000 images from each of three visible far-OOD sources and 5,000 CIFAR-100 training
    images). The held-out test uses the other 5,000 CIFAR-10 test images, different far-OOD
    sources and the CIFAR-100 test images, through exactly this interface.
  * Each detector runs in a separate `python -I` process (sandbox_runner.py) that receives the
    features/logits shuffled and unlabeled, one chunk at a time in lock step (the next chunk is
    sent only after the scores of the previous one came back), cannot open files outside its own
    detector folder and a private temp dir, and cannot start subprocesses or open sockets.
    Labels are loaded only after every detector has returned.
  * Every input is scored twice, in two different orders and chunk sizes; a detector whose
    per-sample score depends on what else is in the batch or what it has seen before (or is
    non-deterministic) fails.
  * The watchdog (TIMEOUT_SECONDS) only guards against hangs; scores never depend on time.
  * Storage is measured from the bytes of the detector folder (state + code), divided by a fixed
    KNN feature bank (50,000 x 512 float32). Above STORAGE_CAP the run fails without scoring.
  * Non-finite or mis-shaped scores, crashes, time-outs, missing required methods: the method
    gets the worst value in every scored metric.

Two experiments are scored from the same detector run:
  cifar10_resnet18_ood_detection: the visible far-OOD sources (resized LSUN, resized and
                                  cropped TinyImageNet), plus storage_ratio_vs_knn;
  cifar10_resnet18_near_ood:      CIFAR-100 training images (near-OOD), same detection metrics.

Metrics (per OOD source, then averaged over the experiment's sources), all tie-aware:
  avg_fpr95 / avg_fpr90: % of OOD accepted at the threshold that accepts >=95% / >=90% of ID;
                         ties with the threshold count as accepted.
  avg_auroc:            Mann-Whitney AUROC with average ranks for ties (x100).
  avg_aupr_in:          average precision with ID as positive, ties grouped (x100).
  detection_error:      min over thresholds of (FNR + FPR)/2 (x100).
  storage_ratio_vs_knn: detector-folder bytes / 102,400,000.

Writes scoring/scores_train.json (ranked) and scoring/scores_train_details.json (per-source
breakdown and failure reasons; not ranked). Run with no arguments to score every method.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HIDDEN = HERE.parents[1] / "data" / "val_features.npz"
REQUIRED = HERE / "required_methods.json"
RUNNER = HERE / "sandbox_runner.py"
SANDBOX_ROOT = HERE / "_sandbox"  # gitignored; container /tmp is too small for large detector folders
EXPERIMENT = "cifar10_resnet18_ood_detection"  # far-OOD suite; also carries the storage metric
NEAR_EXPERIMENT = "cifar10_resnet18_near_ood"
EXPERIMENT_GROUPS = {
    EXPERIMENT: ["lsun_resize", "imagenet_resize", "imagenet_crop"],
    NEAR_EXPERIMENT: ["cifar100_train"],
}
KNN_BANK_BYTES = 50_000 * 512 * 4
STORAGE_CAP = 0.5
TIMEOUT_SECONDS = 3 * 3600
CHUNK_A, CHUNK_B = 1000, 337
CONSISTENCY_RTOL = 1e-4
WORST = {
    "avg_fpr95": 100.0,
    "avg_fpr90": 100.0,
    "avg_auroc": 0.0,
    "avg_aupr_in": 0.0,
    "detection_error": 50.0,
    "storage_ratio_vs_knn": 1.0,
}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
HDR = struct.Struct("<q")


# ----------------------------------------------------------------------------- metrics
def fpr_at_tpr(id_scores: np.ndarray, ood_scores: np.ndarray, tpr: float) -> float:
    """Threshold = largest t with fraction(ID >= t) >= tpr; FPR = fraction(OOD >= t)."""
    ordered = np.sort(id_scores)[::-1]
    k = int(np.ceil(tpr * len(ordered))) - 1
    threshold = ordered[min(max(k, 0), len(ordered) - 1)]
    return float(np.mean(ood_scores >= threshold) * 100.0)


def auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([id_scores, ood_scores]), method="average")
    n_id, n_ood = len(id_scores), len(ood_scores)
    u = ranks[:n_id].sum() - n_id * (n_id + 1) / 2.0
    return float(u / (n_id * n_ood) * 100.0)


def aupr_in(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    scores = np.concatenate([id_scores, ood_scores])
    labels = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    last_of_tie = np.r_[np.nonzero(np.diff(scores))[0], len(scores) - 1]
    tp = np.cumsum(labels)[last_of_tie]
    fp = (last_of_tie + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / labels.sum()
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision) * 100.0)


def detection_error(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Accept iff score >= t, over every distinct t and t = +inf."""
    id_sorted, ood_sorted = np.sort(id_scores), np.sort(ood_scores)
    thresholds = np.r_[np.unique(np.concatenate([id_sorted, ood_sorted])), np.inf]
    fnr = np.searchsorted(id_sorted, thresholds, side="left") / len(id_sorted)
    fpr = (len(ood_sorted) - np.searchsorted(ood_sorted, thresholds, side="left")) / len(ood_sorted)
    return float(np.min(0.5 * (fnr + fpr)) * 100.0)


def detection_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    return {
        "fpr95": fpr_at_tpr(id_scores, ood_scores, 0.95),
        "fpr90": fpr_at_tpr(id_scores, ood_scores, 0.90),
        "auroc": auroc(id_scores, ood_scores),
        "aupr_in": aupr_in(id_scores, ood_scores),
        "detection_error": detection_error(id_scores, ood_scores),
    }


def summarize(scores: np.ndarray, is_id: np.ndarray, group: np.ndarray, names, wanted=None) -> tuple[dict, dict]:
    """Metrics per OOD group (restricted to `wanted` group names if given), then averaged."""
    id_scores = scores[is_id]
    names = [str(n) for n in names]
    wanted = names if wanted is None else list(wanted)
    missing = [w for w in wanted if w not in names]
    if missing:
        raise KeyError(f"OOD groups {missing} not in the evaluation set")
    per_group = {}
    for name in wanted:
        per_group[name] = detection_metrics(id_scores, scores[group == names.index(name)])
    mean = lambda key: float(np.mean([m[key] for m in per_group.values()]))  # noqa: E731
    averaged = {
        "avg_fpr95": mean("fpr95"),
        "avg_fpr90": mean("fpr90"),
        "avg_auroc": mean("auroc"),
        "avg_aupr_in": mean("aupr_in"),
        "detection_error": mean("detection_error"),
    }
    return averaged, per_group


# ----------------------------------------------------------------------------- running detectors
def folder_bytes(path: Path) -> int:
    total = 0
    for root, dirs, files in os.walk(path, followlinks=True):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def discover(outputs: Path) -> dict[str, Path]:
    found = {}
    if not outputs.is_dir():
        return found
    for entry in sorted(outputs.iterdir()):
        det = entry / "detector"
        if entry.is_dir() and NAME_RE.match(entry.name) and (det / "detector.py").is_file():
            found[entry.name] = det
    return found


def required_methods() -> list[str]:
    if not REQUIRED.exists():
        return []
    return sorted({m for ms in json.loads(REQUIRED.read_text()).values() for m in ms})


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("detector process ended")
        buf += chunk
    return bytes(buf)


def _stream_scores(proc, block: np.ndarray, orders: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """Lock-step: send one chunk, wait for its scores, then send the next chunk."""
    if HDR.unpack(_read_exact(proc.stdout, HDR.size))[0] != -1:
        raise ValueError("detector process did not signal readiness")
    passes = []
    for order, chunk in orders:
        out = np.empty(len(order), dtype=np.float64)
        for start in range(0, len(order), chunk):
            idx = order[start : start + chunk]
            buffer = io.BytesIO()
            np.save(buffer, block[idx], allow_pickle=False)
            payload = buffer.getvalue()
            proc.stdin.write(HDR.pack(len(payload)) + payload)
            proc.stdin.flush()
            size = HDR.unpack(_read_exact(proc.stdout, HDR.size))[0]
            res = np.load(io.BytesIO(_read_exact(proc.stdout, size)), allow_pickle=False)
            if res.shape != (len(idx),):
                raise ValueError(f"score() returned shape {res.shape} for {len(idx)} inputs")
            out[idx] = res
        passes.append(out)
    proc.stdin.write(HDR.pack(0))
    proc.stdin.flush()
    return np.stack(passes)


def _new_workdir() -> Path:
    """Per-detector scratch dir: under eval/<side>/_sandbox (workspace disk), else the system temp dir."""
    try:
        SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="oodeval_", dir=SANDBOX_ROOT))
    except OSError:
        return Path(tempfile.mkdtemp(prefix="oodeval_"))


def run_detector(det_dir: Path, features: np.ndarray, logits: np.ndarray, storage_cap: float | None = STORAGE_CAP) -> dict:
    """Score features with the detector in det_dir. Returns dict(status, scores?, storage, reason?)."""
    work = _new_workdir()
    try:
        sandbox = work / "detector"
        shutil.copytree(det_dir, sandbox, symlinks=False, ignore=shutil.ignore_patterns("__pycache__"))
        storage = folder_bytes(sandbox) / KNN_BANK_BYTES
        if storage_cap is not None and storage > storage_cap:
            return {"status": "failed", "storage": storage,
                    "reason": f"detector folder is {storage:.3f} x the KNN bank (cap {storage_cap})"}
        private_tmp = work / "tmp"
        private_tmp.mkdir()
        n = len(features)
        perm = np.random.default_rng(12345).permutation(n)  # row i sent to the child is sample perm[i]
        block = np.concatenate([features[perm], logits[perm]], axis=1).astype(np.float32)
        orders = [(np.arange(n), CHUNK_A), (np.random.default_rng(54321).permutation(n), CHUNK_B)]
        env = dict(os.environ, TMPDIR=str(private_tmp))
        with open(work / "stderr.log", "wb") as err:
            proc = subprocess.Popen([sys.executable, "-I", str(RUNNER), str(sandbox), str(private_tmp),
                                     str(features.shape[1])], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=err, cwd=str(work), env=env)
            timer = threading.Timer(TIMEOUT_SECONDS, proc.kill)
            timer.start()
            try:
                both, error = _stream_scores(proc, block, orders), None
            except Exception as exc:  # crash, protocol violation or watchdog kill
                both, error = None, exc
            finally:
                timed_out = not timer.is_alive() and both is None
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        stderr_tail = (work / "stderr.log").read_bytes().decode(errors="replace")[-3000:]
        if both is None:
            why = "timed out" if timed_out else f"detector process failed (rc={proc.returncode}, {error!r})"
            return {"status": "failed", "storage": storage, "reason": f"{why}: {stderr_tail}"}
        if not np.all(np.isfinite(both)):
            return {"status": "failed", "storage": storage, "reason": "non-finite scores"}
        a, b = both
        spread = float(np.quantile(a, 0.99) - np.quantile(a, 0.01))
        tol = CONSISTENCY_RTOL * max(spread, 1e-12) + 1e-9
        gap = float(np.max(np.abs(a - b)))
        if gap > tol:
            return {"status": "failed", "storage": storage,
                    "reason": f"per-sample scores change with batch order/size (max gap {gap:.3g} > {tol:.3g})"}
        scores = np.empty(n, dtype=np.float64)
        scores[perm] = a
        return {"status": "ok", "storage": storage, "scores": scores}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def worst_values(experiment: str) -> dict:
    """A failed run gets the worst value of every scored metric (storage only in the main experiment)."""
    worst = dict(WORST)
    if experiment != EXPERIMENT:
        worst.pop("storage_ratio_vs_knn")
    return worst


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--scores-out", default="scoring/scores_train.json")
    parser.add_argument("--details-out", default="scoring/scores_train_details.json")
    args = parser.parse_args()

    methods = discover(Path(args.outputs))
    names = sorted(set(methods) | set(required_methods()))
    # Phase 1: run every detector on unlabeled inputs (labels are not loaded yet).
    with np.load(HIDDEN) as data:
        features = data["features"].astype(np.float32)
        logits = data["logits"].astype(np.float32)
    runs = {}
    for name in names:
        if name not in methods:
            runs[name] = {"status": "failed", "reason": "no outputs/<name>/detector/detector.py"}
            continue
        try:
            runs[name] = run_detector(methods[name], features, logits)
        except Exception as exc:  # never let one method stop the others
            runs[name] = {"status": "failed", "reason": f"evaluator error: {exc!r}"}
        print(f"[train] {name}: {runs[name]['status']} {runs[name].get('reason', '')[:300]}", flush=True)
    del features, logits

    # Phase 2: labels, metrics.
    with np.load(HIDDEN) as data:
        is_id, group, group_names = data["is_id"], data["group"], [str(g) for g in data["group_names"]]
    results, details = {exp: {} for exp in EXPERIMENT_GROUPS}, {}
    for name in names:
        run = runs[name]
        if run["status"] != "ok":  # worst value in every scored metric of every experiment
            for exp in EXPERIMENT_GROUPS:
                results[exp][name] = worst_values(exp)
            details[name] = {"status": "failed", "reason": run["reason"]}
            if "storage" in run:
                details[name]["storage_ratio_measured"] = run["storage"]
            continue
        per_source = {}
        for exp, wanted in EXPERIMENT_GROUPS.items():
            averaged, per_group = summarize(run["scores"], is_id, group, group_names, wanted)
            if exp == EXPERIMENT:
                averaged["storage_ratio_vs_knn"] = float(run["storage"])
            results[exp][name] = averaged
            per_source.update(per_group)
        details[name] = {"status": "ok", "per_source": per_source, "storage_bytes": int(run["storage"] * KNN_BANK_BYTES)}

    payload = {"_slice": "train", "experiments": {exp: {"results": res} for exp, res in results.items()}}
    for path, obj in ((Path(args.scores_out), payload), (Path(args.details_out), {"_slice": "train", EXPERIMENT: details})):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
        tmp.replace(path)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

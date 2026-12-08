"""Export the baselines as detector folders under outputs/<name>/detector/.

  energy : energy score on logits (no state)
  msp    : maximum softmax probability (no state)
  pca    : linear PCA reconstruction error on raw features, explained variance 0.9
  knn    : k-th nearest-neighbour distance (k=50) on the full L2-normalised training bank.
           Not exported by default: its state is the whole training bank (storage ratio 1.0),
           which is above the gym's storage cap, so the evaluators record it as failed.

Usage: python -m baseline.run_baselines [--methods energy msp pca] [--out-root outputs]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from data.features import load_fit_set

RUNTIMES = Path(__file__).with_name("runtimes")


def _folder(out_root: Path, name: str, runtime: str) -> Path:
    det = out_root / name / "detector"
    if det.exists():
        shutil.rmtree(det)
    det.mkdir(parents=True)
    shutil.copyfile(RUNTIMES / f"{runtime}.py", det / "detector.py")
    return det


def fit_pca(features: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray, int]:
    x = features.astype(np.float64)
    mean = x.mean(axis=0)
    cov = (x - mean).T @ (x - mean)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.maximum(vals[order], 0), vecs[:, order]
    q = int(np.searchsorted(np.cumsum(vals) / vals.sum(), ratio) + 1)
    q = max(1, min(q, len(vals) - 1))
    return mean, vecs[:, :q], q


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["energy", "msp", "pca"])
    parser.add_argument("--out-root", default="outputs")
    parser.add_argument("--pca-var", type=float, default=0.9)
    parser.add_argument("--knn-k", type=int, default=50)
    args = parser.parse_args()
    out_root = Path(args.out_root)
    fit = None
    for name in args.methods:
        config = {"method": name}
        if name in ("energy", "msp"):
            _folder(out_root, name, name)
        elif name == "pca":
            fit = fit or load_fit_set()
            mean, comps, q = fit_pca(fit["features"], args.pca_var)
            det = _folder(out_root, name, "pca")
            np.savez(det / "state.npz", mean=mean.astype(np.float32), components=comps.astype(np.float32))
            config.update({"exp_var": args.pca_var, "q": q})
        elif name == "knn":
            fit = fit or load_fit_set()
            bank = fit["features"] / (np.linalg.norm(fit["features"], axis=1, keepdims=True) + 1e-10)
            det = _folder(out_root, name, "knn")
            np.save(det / "bank.npy", bank.astype(np.float32))
            (det / "k.txt").write_text(str(args.knn_k))
            config.update({"k": args.knn_k})
        else:
            raise ValueError(f"unknown baseline {name}")
        (out_root / name / "config.json").write_text(json.dumps(config, indent=2))
        print(f"[baselines] exported {name}")


if __name__ == "__main__":
    main()

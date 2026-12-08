"""Fit the paper's KPCA detector on CIFAR-10 training features and export it.

Reference configuration (paper's CIFAR-10 / ResNet-18 standard-training setting for the
RFF variant, official NeurIPS'24 code `run_detection.sh`: gamma=2, M=2048, ratio=0.8):
    python -m method.run_kpca --name kpca_rff --approx rff --gamma 2 --M 2048 --exp-var 0.8 --seed 0

Output: outputs/<name>/detector/ (detector.py + state.npz), scored by scripts/evaluate*.sh.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from data.features import load_fit_set
from method.kpca_detector import export_detector, fit_linear, fit_nystrom, fit_rff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="kpca_rff")
    parser.add_argument("--out-root", default="outputs")
    parser.add_argument("--approx", choices=["rff", "nystrom", "cosine", "linear"], default="rff")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--M", type=int, default=2048)
    parser.add_argument("--exp-var", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cosine", action="store_true", help="ablation: skip phi_cos")
    parser.add_argument("--landmarks", choices=["low_energy", "high_energy", "uniform"], default="low_energy")
    parser.add_argument("--react-percentile", type=float, default=None,
                        help="ReAct fusion (paper Table 3): clip at this percentile of training activations")
    args = parser.parse_args()

    start = time.time()
    fit = load_fit_set()
    feats, logits = fit["features"], fit["logits"]
    react = None
    if args.react_percentile is not None:
        react = float(np.percentile(feats, args.react_percentile))
        logits = np.minimum(feats, react) @ fit["fc_weight"].T + fit["fc_bias"]
    if args.approx == "rff":
        fitted = fit_rff(feats, args.gamma, args.M, args.exp_var, args.seed, normalize_input=not args.no_cosine,
                         react_threshold=react)
    elif args.approx == "nystrom":
        fitted = fit_nystrom(feats, logits, args.gamma, args.M, args.exp_var, landmarks=args.landmarks,
                             seed=args.seed, react_threshold=react)
    else:
        fitted = fit_linear(feats, args.exp_var, cosine=args.approx == "cosine")
    config = {**vars(args), "react_threshold": react, "fit_samples": int(len(feats)),
              "fit_seconds": round(time.time() - start, 1)}
    det = export_detector(fitted, Path(args.out_root) / args.name, config, fc=(fit["fc_weight"], fit["fc_bias"]))
    print(f"[run_kpca] {args.name}: q={fitted['q']} -> {det} ({config['fit_seconds']}s)")


if __name__ == "__main__":
    main()

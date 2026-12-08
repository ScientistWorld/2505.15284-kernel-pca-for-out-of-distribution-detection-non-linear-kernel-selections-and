"""Extract frozen-backbone features for the CIFAR-10 training set (the in-distribution fit set).

Writes data/downloads/features/cifar10_train.npz with
  features  (50000, 512) float16   penultimate features
  logits    (50000, 10)  float32   fc(features) recomputed from the float16 features
  labels    (50000,)     int64
  fc_weight (10, 512)    float32   final linear layer of the backbone
  fc_bias   (10,)        float32

Deterministic given the public CIFAR-10 training batches and the public checkpoint
(run on CPU). Usage: python -m data.build_train_features [--force]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.backbone import CHECKPOINT, extract_features, fc_parameters, load_backbone, logits_from_features, quantize
from data.images import load_cifar10_train

OUT = Path("data/downloads/features/cifar10_train.npz")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"[build_train_features] {out} exists; skipping")
        return
    torch.set_grad_enabled(False)
    start = time.time()
    model = load_backbone(CHECKPOINT)
    weight, bias = fc_parameters(model)
    images, labels = load_cifar10_train()
    feats = quantize(extract_features(model, images))
    logits = logits_from_features(feats, weight, bias)
    acc = float((logits.argmax(1) == labels).mean() * 100)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.npz")
    np.savez(tmp, features=feats, logits=logits, labels=labels, fc_weight=weight, fc_bias=bias)
    tmp.replace(out)
    meta = {"n": int(len(labels)), "train_accuracy": acc, "seconds": round(time.time() - start, 1)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[build_train_features] wrote {out}: {meta}")


if __name__ == "__main__":
    main()

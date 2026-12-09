"""One-time builder for the visible validation set and the hidden test set.

Run once (CPU is fine); its two products are committed:
  data/val_features.npz          visible validation set (train-side evaluator, method tuning)
  eval/test/hidden_features.npz  hidden test set (only eval/test/ reads it)

Both are frozen-backbone features (data/backbone.py), float16-rounded, logits = fc(features).

In-distribution: the 10,000 CIFAR-10 test images are split once with a fixed seed into
two disjoint halves of 5,000: half A is visible, half B is hidden. The raw CIFAR-10 test
images are only fetched into eval/test/_cache (see download_hidden.sh), never into data/.

OOD, hidden (the paper's CIFAR-10 suite, Table 7 / KNN protocol): SVHN, LSUN (crop),
iSUN, Textures (DTD), Places365 -- 3,000 images sampled from each; plus, for the near-OOD
experiment, all 10,000 CIFAR-100 test images (fetched into eval/test/_cache only).
OOD, visible: different far-OOD sources (ODIN's resized LSUN / TinyImageNet, TinyImageNet
crop), so a detector tuned on visible OOD images is not tuned on the hidden far-OOD sources;
for near-OOD, 5,000 CIFAR-100 *training* images (same distribution, different images).

Usage:
  python eval/test/build_splits.py                 # extract (cached) and write both files
  python eval/test/build_splits.py --val-groups lsun_resize imagenet_resize
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.backbone import CHECKPOINT, extract_features, fc_parameters, load_backbone, logits_from_features, quantize  # noqa: E402
from data.images import list_images, load_cifar10_batches, load_cifar100_split, load_image_files, load_svhn_mat  # noqa: E402

CACHE = Path("eval/test/_cache")
FEATURE_CACHE = CACHE / "features"
HIDDEN_OUT = Path("eval/test/hidden_features.npz")
VAL_OUT = Path("data/val_features.npz")
SPLIT_SEED = 20261208
PER_GROUP = 3000
ID_HALF = 5000

HIDDEN_GROUPS = ["svhn", "lsun_crop", "isun", "textures", "places365", "cifar100"]
VAL_CANDIDATES = ["lsun_resize", "imagenet_resize", "imagenet_crop", "cifar100_train"]
DEFAULT_VAL_GROUPS = ["lsun_resize", "imagenet_resize", "imagenet_crop", "cifar100_train"]
GROUP_SIZE = {"cifar100": 10000, "cifar100_train": 5000}  # others: PER_GROUP


def group_images(name: str) -> np.ndarray:
    if name == "svhn":
        return load_svhn_mat(CACHE / "svhn/test_32x32.mat")
    if name == "lsun_crop":
        return _files(CACHE / "LSUN")
    if name == "isun":
        return _files(CACHE / "iSUN")
    if name == "textures":
        return _files(CACHE / "dtd/dtd/images")
    if name == "places365":
        return _files(CACHE / "places365/val_256")
    if name == "lsun_resize":
        return _files(Path("data/downloads/ood_val/LSUN_resize"))
    if name == "imagenet_resize":
        return _files(Path("data/downloads/ood_val/Imagenet_resize"))
    if name == "imagenet_crop":
        return _files(Path("data/downloads/ood_val/Imagenet"))
    if name == "cifar100":  # hidden near-OOD: the CIFAR-100 test set (never in data/)
        return load_cifar100_split(CACHE / "cifar-100-python", "test")[0]
    if name == "cifar100_train":  # visible near-OOD
        return load_cifar100_split(Path("data/downloads/cifar-100-python"), "train")[0]
    raise KeyError(name)


def _files(root: Path):
    paths = list_images(root)
    if not paths:
        raise FileNotFoundError(f"no images under {root}")
    return paths


def sample(name: str, pool) -> np.ndarray:
    rng = np.random.default_rng(SPLIT_SEED + zlib.crc32(name.encode()))
    idx = np.sort(rng.choice(len(pool), size=min(GROUP_SIZE.get(name, PER_GROUP), len(pool)), replace=False))
    if isinstance(pool, np.ndarray):
        return pool[idx]
    return load_image_files([pool[i] for i in idx])


def cached_features(name: str, model, weight, bias, images_fn) -> dict[str, np.ndarray]:
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    path = FEATURE_CACHE / f"{name}_{GROUP_SIZE.get(name, PER_GROUP)}.npz" if name in GROUP_SIZE else FEATURE_CACHE / f"{name}.npz"
    if path.exists():
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
    images, extra = images_fn()
    feats = quantize(extract_features(model, images))
    logits = logits_from_features(feats, weight, bias)
    payload = {"features": feats, "logits": logits, **extra}
    np.savez(path, **payload)
    print(f"[build_splits] extracted {name}: {feats.shape}")
    return payload


def assemble(id_part: dict, groups: list[str], parts: dict[str, dict]) -> dict[str, np.ndarray]:
    feats = [id_part["features"]] + [parts[g]["features"] for g in groups]
    logits = [id_part["logits"]] + [parts[g]["logits"] for g in groups]
    group = [np.full(len(id_part["features"]), -1, dtype=np.int16)]
    group += [np.full(len(parts[g]["features"]), k, dtype=np.int16) for k, g in enumerate(groups)]
    group = np.concatenate(group)
    return {
        "features": np.concatenate(feats).astype(np.float16),
        "logits": np.concatenate(logits).astype(np.float32),
        "is_id": group < 0,
        "group": group,
        "group_names": np.array(groups),
        "id_labels": id_part["labels"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-groups", nargs="+", default=DEFAULT_VAL_GROUPS, choices=VAL_CANDIDATES)
    parser.add_argument("--extract-candidates", action="store_true", help="also cache every visible candidate group")
    args = parser.parse_args()

    import torch

    torch.set_grad_enabled(False)
    model = load_backbone(CHECKPOINT)
    weight, bias = fc_parameters(model)

    def cifar_test():
        images, labels = load_cifar10_batches(CACHE / "cifar-10-batches-py", ["test_batch"])
        return images, {"labels": labels}

    c10 = cached_features("cifar10_test", model, weight, bias, cifar_test)
    acc = float((c10["logits"].argmax(1) == c10["labels"]).mean() * 100)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(c10["features"]))
    half_a, half_b = np.sort(perm[:ID_HALF]), np.sort(perm[ID_HALF:])
    take = lambda idx: {k: v[idx] for k, v in c10.items()}  # noqa: E731

    parts = {}
    wanted = HIDDEN_GROUPS + (VAL_CANDIDATES if args.extract_candidates else list(args.val_groups))
    for name in wanted:
        parts[name] = cached_features(name, model, weight, bias, lambda n=name: (sample(n, group_images(n)), {}))

    hidden = assemble(take(half_b), HIDDEN_GROUPS, parts)
    val = assemble(take(half_a), list(args.val_groups), parts)
    np.savez_compressed(HIDDEN_OUT, **hidden)
    np.savez_compressed(VAL_OUT, **val)
    meta = {
        "cifar10_test_accuracy": acc,
        "split_seed": SPLIT_SEED,
        "per_group": PER_GROUP,
        "group_size_overrides": GROUP_SIZE,
        "hidden_groups": HIDDEN_GROUPS,
        "val_groups": list(args.val_groups),
        "hidden_n": int(len(hidden["features"])),
        "val_n": int(len(val["features"])),
    }
    (CACHE / "build_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[build_splits] {meta}")


if __name__ == "__main__":
    main()

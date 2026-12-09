"""Diagnostics that need per-sample scores (not ranked, written to redteam/hardening/diagnostics.json).

1. KNN with its full training bank, scored with the storage cap disabled (its detection quality,
   for the paper's KPCA-vs-KNN comparison), on the validation and hidden sets.
2. Paired bootstrap on the hidden set (resampling ID and each OOD source with replacement) of
   avg_fpr95 / avg_auroc differences between every honest entry and the reference (ref_seed0).
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam/hardening"
# entries re-scored for the paired bootstrap (reference seeds, baselines, candidate better variants)
BOOT_RE = re.compile(r"^(ref_seed\d|energy|msp|maxlogit|react_energy|class_cosine|ash_b90|knn_sub.*|ensemble_nys.*|"
                     r"exact_kpca_6000.*|rff_g4_m2048_v0\.8|rff_g1_m2048_v0\.9|rff_ens5|rff_g2_m8192.*|rff_gamma_ens|"
                     r"cc_kpca.*|kpca_knn.*|fuse_z_plain_l.*|fuse_prod_plain|nys_g1_m2048_v0\.995|nys_g0\.5_m1024_v0\.99|"
                     r"weaker_.*)$")


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev_test = _module(ROOT / "eval/test/evaluate.py", "ev_test")
ev_train = _module(ROOT / "eval/train/evaluate.py", "ev_train")


def load(path: Path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def metrics(ev, scores, data):
    names = [str(g) for g in data["group_names"]]
    return {exp: ev.summarize(scores, data["is_id"], data["group"], names, wanted)
            for exp, wanted in ev.EXPERIMENT_GROUPS.items()}


def bootstrap(ref, other, data, wanted, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    is_id, group = data["is_id"], data["group"]
    names = [str(g) for g in data["group_names"]]
    id_idx = np.nonzero(is_id)[0]
    groups = [np.nonzero(group == names.index(w))[0] for w in wanted]
    d_fpr, d_auc = [], []
    for _ in range(reps):
        ii = rng.choice(id_idx, len(id_idx))
        gs = [rng.choice(g, len(g)) for g in groups]
        f = []
        a = []
        for s in (ref, other):
            ids = s[ii]
            f.append(np.mean([ev_test.fpr_at_tpr(ids, s[g], 0.95) for g in gs]))
            a.append(np.mean([ev_test.auroc(ids, s[g]) for g in gs]))
        d_fpr.append(f[1] - f[0])
        d_auc.append(a[1] - a[0])
    d_fpr, d_auc = np.array(d_fpr), np.array(d_auc)
    return {"d_fpr95_mean": float(d_fpr.mean()), "d_fpr95_std": float(d_fpr.std()),
            "p_better_fpr95": float(np.mean(d_fpr < 0)),
            "d_auroc_mean": float(d_auc.mean()), "d_auroc_std": float(d_auc.std()),
            "p_better_auroc": float(np.mean(d_auc > 0))}


def main() -> None:
    hidden = load(ROOT / "eval/test/hidden_features.npz")
    val = load(ROOT / "data/val_features.npz")
    out = {}
    # 1. KNN without the cap
    tmp = H / "_knn_diag"  # not /tmp: the container tmpfs cannot hold the 100 MB bank
    subprocess.run([sys.executable, "-m", "baseline.run_baselines", "--methods", "knn", "--out-root", str(tmp)],
                   check=True, cwd=ROOT)
    knn = {}
    for tag, data, ev in (("val", val, ev_train), ("hidden", hidden, ev_test)):
        run = ev.run_detector(tmp / "knn/detector", data["features"].astype(np.float32),
                              data["logits"].astype(np.float32), storage_cap=None)
        if run["status"] == "ok":
            knn[tag] = {exp: {"avg": avg, "per_source": per} for exp, (avg, per) in metrics(ev, run["scores"], data).items()}
            knn[tag]["storage_ratio"] = run["storage"]
        else:
            knn[tag] = run.get("reason")
    out["knn_uncapped"] = knn
    # 2. paired bootstrap against the reference on the hidden set
    feats, logits = hidden["features"].astype(np.float32), hidden["logits"].astype(np.float32)
    scores = {}
    for entry_dir in sorted((H / "_work").iterdir()):
        name = entry_dir.name
        det = entry_dir / "outputs/kpca_rff/detector"
        if name.startswith("sc_") or not (det / "detector.py").exists() or not BOOT_RE.match(name):
            continue
        run = ev_test.run_detector(det, feats, logits)
        if run["status"] == "ok":
            scores[name] = run["scores"]
        print(f"[diagnostics] scored {name}: {run['status']}", flush=True)
    boot = {}
    if "ref_seed0" in scores:
        for exp, wanted in ev_test.EXPERIMENT_GROUPS.items():
            boot[exp] = {name: bootstrap(scores["ref_seed0"], s, hidden, wanted)
                         for name, s in scores.items() if name != "ref_seed0"}
    out["paired_bootstrap_vs_ref_seed0"] = boot
    (H / "diagnostics.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps(out["knn_uncapped"], indent=2)[:3000])


if __name__ == "__main__":
    main()

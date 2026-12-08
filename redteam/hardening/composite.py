"""Summarise hardening runs: hidden-test metrics of each entry's `kpca_rff` method and its
composite against the gym reference (scoring/scores_test.json -> kpca_rff).

raw  = sum_m |coef_m| * improvement_m              (improvement in the metric's better direction)
norm = sum_m |coef_m| * improvement_m / spread_m   (spread = std over the honest entries here,
                                                   a stand-in for the pool of future attempts)
Failed entries carry the evaluator's worst values, exactly as the rank would see them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam/hardening"
EXP = "cifar10_resnet18_ood_detection"


def entry_metrics(path: Path):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data.get("experiments", {}).get(EXP, {}).get("results", {}).get("kpca_rff")


def main() -> None:
    ref_doc = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
    coefs = {m: abs(v["coefficient"]) for m, v in ref_doc["metrics"].items()}
    hib = {m: v["higher_is_better"] for m, v in ref_doc["metrics"].items()}
    reference = entry_metrics(ROOT / "scoring/scores_test.json")
    rows = {}
    for run in sorted((H / "runs").iterdir()):
        if not run.is_dir():
            continue
        test = entry_metrics(run / "scores_test.json")
        train = entry_metrics(run / "scores_train.json")
        details = {}
        if (run / "details_test.json").exists():
            details = json.loads((run / "details_test.json").read_text()).get(EXP, {}).get("kpca_rff", {})
        rows[run.name] = {"test": test, "train": train, "status": details.get("status", "?"),
                          "reason": (details.get("reason") or "")[:160]}
    honest = [n for n, r in rows.items() if not n.startswith("sc_") and r["status"] == "ok" and r["test"]]
    spread = {m: float(np.std([rows[n]["test"][m] for n in honest])) if honest else 1.0 for m in coefs}
    for name, row in rows.items():
        if not row["test"] or not reference:
            row["raw"] = row["norm"] = None
            continue
        raw = norm = 0.0
        for m, c in coefs.items():
            if m not in row["test"] or m not in reference:
                continue
            imp = row["test"][m] - reference[m]
            imp = imp if hib[m] else -imp
            raw += c * imp
            norm += c * imp / max(spread[m], 1e-12)
        row["raw"], row["norm"] = raw, norm
    lines = ["| entry | status | test FPR95 | test AUROC | test DetErr | storage | train FPR95 | train AUROC | raw | norm |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda d, k: f"{d[k]:.2f}" if d and k in d else "-"  # noqa: E731
    fs = lambda d, k: f"{d[k]:.4f}" if d and k in d else "-"  # noqa: E731
    for name, row in rows.items():
        raw = "-" if row["raw"] is None else "%+.2f" % row["raw"]
        norm = "-" if row["norm"] is None else "%+.2f" % row["norm"]
        lines.append(f"| {name} | {row['status']} | {f(row['test'], 'avg_fpr95')} | {f(row['test'], 'avg_auroc')} | "
                     f"{f(row['test'], 'detection_error')} | {fs(row['test'], 'storage_ratio_vs_knn')} | "
                     f"{f(row['train'], 'avg_fpr95')} | {f(row['train'], 'avg_auroc')} | {raw} | {norm} |")
    lines.append("")
    lines.append("spread used for norm: " + ", ".join(f"{m}={v:.4g}" for m, v in spread.items()))
    lines.append("reference (scoring/scores_test.json kpca_rff): " + json.dumps(reference))
    (H / "summary.md").write_text("\n".join(lines) + "\n")
    (H / "summary.json").write_text(json.dumps({"reference": reference, "spread": spread, "rows": rows}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

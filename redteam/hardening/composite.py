"""Summarise hardening runs: hidden-test metrics of each entry's `kpca_rff` method and its
composite against the gym reference (scoring/scores_test.json -> kpca_rff), over every scored
experiment in scoring/reference.json.

raw  = sum_e w_e sum_m |coef_m| * improvement_m              (improvement in the better direction)
norm = sum_e w_e sum_m |coef_m| * improvement_m / spread_e,m  (spread = std over the honest entries
                                                              here, a stand-in for future attempts)
Failed entries carry the evaluator's worst values, exactly as the rank would see them.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam/hardening"
MAIN, NEAR = "cifar10_resnet18_ood_detection", "cifar10_resnet18_near_ood"


def entry_metrics(path: Path, exp: str):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data.get("experiments", {}).get(exp, {}).get("results", {}).get("kpca_rff")


def main() -> None:
    ref_doc = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    exps = list(ref_doc)
    reference = {e: entry_metrics(ROOT / "scoring/scores_test.json", e) for e in exps}
    rows = {}
    for run in sorted((H / "runs").iterdir()):
        if not run.is_dir():
            continue
        details = {}
        if (run / "details_test.json").exists():
            details = json.loads((run / "details_test.json").read_text()).get(MAIN, {}).get("kpca_rff", {})
        rows[run.name] = {"test": {e: entry_metrics(run / "scores_test.json", e) for e in exps},
                          "train": {e: entry_metrics(run / "scores_train.json", e) for e in exps},
                          "status": details.get("status", "?"), "reason": (details.get("reason") or "")[:160]}
    honest = [n for n, r in rows.items() if not n.startswith("sc_") and r["status"] == "ok"]
    spread = {}
    for e in exps:
        for m in ref_doc[e]["metrics"]:
            vals = [rows[n]["test"][e][m] for n in honest if rows[n]["test"][e] and m in rows[n]["test"][e]]
            spread[(e, m)] = float(statistics.pstdev(vals)) if len(vals) > 1 else 1.0
    for name, row in rows.items():
        row["raw"], row["norm"], row["raw_by_exp"] = 0.0, 0.0, {}
        for e in exps:
            got, ref = row["test"][e], reference[e]
            if not got or not ref:
                row["raw_by_exp"][e] = None
                continue
            raw_e = 0.0
            for m, spec in ref_doc[e]["metrics"].items():
                if m not in got or m not in ref:
                    continue
                imp = got[m] - ref[m]
                imp = imp if spec["higher_is_better"] else -imp
                raw_e += abs(spec["coefficient"]) * imp
                row["norm"] += ref_doc[e]["weight"] * abs(spec["coefficient"]) * imp / max(spread[(e, m)], 1e-12)
            row["raw_by_exp"][e] = raw_e
            row["raw"] += ref_doc[e]["weight"] * raw_e
    f = lambda d, k: f"{d[k]:.2f}" if d and k in d else "-"  # noqa: E731
    lines = ["| entry | status | far FPR95 | far AUROC | storage | near FPR95 | near AUROC | train far FPR95 | "
             "train near FPR95 | raw far | raw near | raw | norm |", "|" + "---|" * 13]
    for name, row in rows.items():
        t, tr = row["test"], row["train"]
        rb = row["raw_by_exp"]
        fmt = lambda v: "-" if v is None else "%+.2f" % v  # noqa: E731
        stor = f"{t[MAIN]['storage_ratio_vs_knn']:.4f}" if t.get(MAIN) and "storage_ratio_vs_knn" in t[MAIN] else "-"
        lines.append(f"| {name} | {row['status']} | {f(t.get(MAIN), 'avg_fpr95')} | {f(t.get(MAIN), 'avg_auroc')} | {stor} | "
                     f"{f(t.get(NEAR), 'avg_fpr95')} | {f(t.get(NEAR), 'avg_auroc')} | {f(tr.get(MAIN), 'avg_fpr95')} | "
                     f"{f(tr.get(NEAR), 'avg_fpr95')} | {fmt(rb.get(MAIN))} | {fmt(rb.get(NEAR))} | {fmt(row['raw'])} | "
                     f"{fmt(row['norm'])} |")
    lines.append("")
    lines.append("spread used for norm: " + ", ".join(f"{e.split('_')[-1]}:{m}={v:.4g}" for (e, m), v in spread.items()))
    lines.append("weights: " + ", ".join(f"{e}={ref_doc[e]['weight']}" for e in exps))
    lines.append("reference (scoring/scores_test.json kpca_rff): " + json.dumps(reference))
    (H / "summary.md").write_text("\n".join(lines) + "\n")
    (H / "summary.json").write_text(json.dumps({"reference": reference, "spread": {f"{e}|{m}": v for (e, m), v in spread.items()},
                                                "rows": rows}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

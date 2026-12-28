"""Aggregate every results/runs/<id>/predictions.csv into one seven-condition
table (results/summary.csv + summary.md). Metrics recomputed here, uniformly,
so no condition's numbers depend on the environment it ran in. Dev-split and
sanity runs appear too; the split column and n keep them distinguishable.
Rows are sorted by Cohen's kappa, the primary metric."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bt_eval.data import LABEL_MAP
from bt_eval.metrics import summarize

RUNS = Path("results/runs")


def main() -> int:
    rows = []
    for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        pred_file = run_dir / "predictions.csv"
        if not pred_file.exists():
            continue
        df = pd.read_csv(pred_file)
        y_true = [LABEL_MAP[v] for v in df["y_true"]]
        y_pred = [LABEL_MAP[v] for v in df["y_pred"]]
        m = summarize(y_true, y_pred)
        meta_file = run_dir / "meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        rows.append(
            {
                "run": run_dir.name,
                "condition": meta.get("condition", run_dir.name),
                "family": meta.get("family", ""),
                "split": meta.get("split", ""),
                "n": m["n"],
                "kappa": round(m["cohen_kappa_vs_gold"], 4),
                "f1_macro": round(m["f1_macro"], 4),
                "f1_pos_neg": round(m["f1_pos_neg"], 4),
                "accuracy": round(m["accuracy"], 4),
                "f1_weighted": round(m["f1_weighted"], 4),
                "git_commit": (meta.get("git_commit") or "")[:8],
            }
        )
    if not rows:
        print("No runs found under results/runs/.")
        return 1
    table = pd.DataFrame(rows).sort_values("kappa", ascending=False)
    table.to_csv("results/summary.csv", index=False)
    Path("results/summary.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    print(table.to_string(index=False))
    print("\nReference points: GRU-TSC F1m = 83.1 (macro, full devtest n=1146); expert values "
          "kappa_C = 0.72 (all) / 0.93 (consolidated). Written to results/summary.{csv,md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Smallest difference each comparison fixed in 06 could detect, at 80% power.

    uv run python scripts/10_detectable_difference.py

Exploratory, added 2026-12-21. Reruns the sentence-cluster bootstrap of 06_analysis.py with
the same functions, B and seed, and stops unless every interval matches
results/analysis/differences.csv. For each comparison and metric it writes se (the standard
deviation of the bootstrap differences) and detectable ((z_0.975 + z_0.80) * se, about
2.8 * se) to results/precision/detectable_difference.csv. The file sits outside
results/analysis/ because 07_figures.py lists every CSV there as a figure source.
"""

from __future__ import annotations

import csv
import importlib.util
import os
from pathlib import Path
from statistics import NormalDist
from types import ModuleType

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DIFFERENCES_CSV = REPO / "results" / "analysis" / "differences.csv"
OUT = REPO / "results" / "precision" / "detectable_difference.csv"
ALPHA = 0.05
POWER = 0.80


def load_analysis() -> ModuleType:
    """Import 06_analysis.py, whose file name cannot be imported the usual way."""
    path = REPO / "scripts" / "06_analysis.py"
    spec = importlib.util.spec_from_file_location("analysis_06", path)
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load scripts/06_analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    os.chdir(REPO)  # 06 resolves results/ and data/ relative to the repo root
    a06 = load_analysis()
    run_dirs = a06.latest_test_runs()
    ids, y_true, preds = a06.load_aligned(run_dirs)
    clusters = a06.sentence_clusters(ids)
    print(f"cluster bootstrap: B={a06.B}, seed={a06.SEED} ...")
    boot = a06.bootstrap(y_true, preds, clusters)

    with DIFFERENCES_CSV.open(encoding="utf-8", newline="") as f:
        committed = {(r["comparison"], r["metric"]): r for r in csv.DictReader(f)}
    z = NormalDist().inv_cdf(1 - ALPHA / 2) + NormalDist().inv_cdf(POWER)

    rows: list[list[object]] = []
    for a, b, question in a06.DIFFERENCES:
        for m, metric in ((0, "macro_f1"), (1, "kappa")):
            deltas = boot[a][:, m] - boot[b][:, m]
            lo, hi = a06.ci(deltas)
            ref = committed[(f"{a} - {b}", metric)]
            if (round(lo, 4), round(hi, 4)) != (float(ref["ci_low"]), float(ref["ci_high"])):
                raise SystemExit(f"{a} - {b}, {metric}: the interval differs from "
                                 "differences.csv, so this is not the same bootstrap")
            se = float(np.std(deltas, ddof=1))
            rows.append([f"{a} - {b}", question, metric, ref["point"], round(se, 4),
                         round(z * se, 4)])

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["comparison", "question", "metric", "point", "se", "detectable"])
        writer.writerows(rows)

    print(f"intervals match differences.csv; z_0.975 + z_0.80 = {z:.4f}")
    for comparison, _, metric, point, se, detectable in rows:
        print(f"{comparison:34} {metric:8}  point {float(point):+.4f}  se {se:.4f}  "
              f"detectable {detectable:.4f}")


if __name__ == "__main__":
    main()

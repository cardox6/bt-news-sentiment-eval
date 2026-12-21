"""Summarise the inference timings of the fine-tuned models.

    uv run python scripts/09_latency.py

The timings come from notebooks/time_finetuned_inference.ipynb, run on Colab after the
analysis fixed on 2026-08-04, so they are exploratory. Each results/runs/latency_*
folder holds timings.csv (one row per test instance and pass) and meta.json (hardware,
threads, versions and the time for one batched pass over all instances).

For every model and device the script reports the median and the 95th percentile per
instance, computed the way 06_analysis.py computes the LLM call latencies (linear
interpolation between order statistics), and the time per instance in the batched pass.
If a model and device were timed more than once, the newest folder counts.

Writes results/latency/summary.csv, outside results/analysis/ because 07_figures.py
lists every CSV there as a figure source.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results" / "runs"
OUT = REPO / "results" / "latency" / "summary.csv"


def quantile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation between order statistics, as in pandas' default quantile."""
    k = (len(sorted_values) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def main() -> None:
    newest: dict[tuple[str, str], Path] = {}
    for run_dir in sorted(RUNS.glob("latency_*")):  # sorted by name, so the newest stamp wins
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        newest[(meta["condition"], meta["device"])] = run_dir
    if not newest:
        raise SystemExit("no results/runs/latency_* folders found")

    rows: list[list[object]] = []
    for (condition, device), run_dir in sorted(newest.items()):
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        with (run_dir / "timings.csv").open(encoding="utf-8", newline="") as f:
            ms = sorted(float(r["latency_ms"]) for r in csv.DictReader(f))
        batched = meta["throughput_total_seconds"] / meta["data"]["n"] * 1000
        rows.append([condition, meta["model"], device, meta["device_name"],
                     meta["torch_threads"], len(ms), round(quantile(ms, 0.50), 3),
                     round(quantile(ms, 0.95), 3), round(batched, 3), run_dir.name])

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["condition", "model", "device", "device_name", "torch_threads",
                         "n_timings", "latency_ms_p50", "latency_ms_p95",
                         "batched_ms_per_instance", "run"])
        writer.writerows(rows)

    for condition, _, device, _, _, _, p50, p95, batched, _ in rows:
        print(f"{condition:14} {device:4}  p50 {p50:8.1f} ms   p95 {p95:8.1f} ms   "
              f"batched {batched:7.1f} ms per instance")


if __name__ == "__main__":
    main()

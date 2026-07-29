"""Run-folder convention: the reproducibility contract in code.

results/runs/<condition>_<UTC timestamp>/
    predictions.csv  columns: sentence_id, mention, y_true, y_pred (string labels)
    meta.json        condition, model id, seed, git commit, env, cost fields
    calls.csv        (LLM conditions only) per-call tokens, latency, cache hit

Run folders are committed: each is ~100 KB of CSV/JSON and is the evidence base
every thesis number traces back to (commit + run folder).
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("results/runs")


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def new_run(condition: str, results_dir: Path = RESULTS_DIR) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = results_dir / f"{condition}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_run(
    run_dir: Path,
    predictions: pd.DataFrame,
    meta: dict,
    metrics: dict | None = None,
) -> None:
    required = {"sentence_id", "mention", "y_true", "y_pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions is missing required columns: {sorted(missing)}")
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    full_meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        **meta,
    }
    (run_dir / "meta.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
    if metrics is not None:
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

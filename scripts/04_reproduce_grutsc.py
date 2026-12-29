"""Reproduce GRU-TSC (Hamborg & Donnay 2021) locally, on two evaluation sets:

  devtest  1,146 instances  the set the published F1m = 83.1 refers to; landing
                            near it means the pipeline works end-to-end
  test       803 instances  the thesis test set, giving the seven-condition
                            table its reference row on the same instances as
                            every other condition

F1m means macro F1 (stated in the paper); weighted is written too, as a diagnostic.
The model loads once and predicts both sets in one invocation.

Self-contained on purpose: NewsSentiment pins transformers<=4.24, torch<2.1,
python<3.12, which conflict with the main environment. Run it in a throwaway env
(the numpy pin matters: newer numpy breaks that torch's numpy bridge):

    uv run --no-project --python 3.11 --with "NewsSentiment==1.2.28" --with "numpy<2" python scripts/04_reproduce_grutsc.py

The two committed runs (2026-07-29) record only the Python version, 3.11.15. They
installed NewsSentiment without a version pin; 1.2.28 was the newest release then,
as it had been since 2023-12-20. Runs made with this script since 2026-12-17 also
record the NewsSentiment, torch, transformers and numpy versions in meta.json.

First run downloads the ~500 MB model; expect roughly a second per instance on
CPU, so both sets together are ~30 minutes. Only stdlib + NewsSentiment's own
dependencies are used; no bt_eval import.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

INV_LABEL_MAP = {1: "positive", 0: "neutral", -1: "negative"}
LABEL_MAP = {v: k for k, v in INV_LABEL_MAP.items()}
_POLARITY_NORM = {-1: -1, 0: 0, 1: 1, 2: -1, 4: 0, 6: 1}

PUBLISHED_F1M_DEVTEST = 83.1
SPLITS = ("devtest", "test")


def load_examples(path: Path) -> list[dict]:
    """Minimal mirror of bt_eval.data parsing (flat and nested schemas)."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "targets" in r:
                sentence = r.get("sentence") or r["sentence_normalized"]
                sid = str(r.get("id") or r.get("primary_gid") or "")
                for t in r["targets"]:
                    rows.append(
                        {
                            "sentence": sentence,
                            "mention": t["mention"],
                            "from": int(t["from"]),
                            "to": int(t["to"]),
                            "label": _POLARITY_NORM[int(float(t["polarity"]))],
                            "sentence_id": str(t.get("Input.gid") or t.get("gid") or sid),
                        }
                    )
            else:
                rows.append(
                    {
                        "sentence": r["sentence"],
                        "mention": r["mention"],
                        "from": int(r["from"]),
                        "to": int(r["to"]),
                        "label": _POLARITY_NORM[int(float(r["polarity"]))],
                        "sentence_id": str(r["id"]),
                    }
                )
    return rows


def infer_one(tsc: object, left: str, target: str, right: str) -> str:
    """NewsSentiment 1.2.28 returns all three classes as a tuple of dicts.

    The most probable class is picked by class_prob explicitly; trusting the
    tuple's order would label everything negative if it were ordered by class
    id instead of probability. Older/newer versions returning a single dict or
    a list still work.
    """
    try:
        result = tsc.infer_from_text(left, target, right)  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        result = tsc.infer(targets=[(left, target, right)])[0]  # type: ignore[attr-defined]
    if isinstance(result, (list, tuple)):
        dicts = [r for r in result if isinstance(r, dict)]
        if dicts and all("class_prob" in r for r in dicts):
            result = max(dicts, key=lambda r: r["class_prob"])
        elif dicts:
            result = dicts[0]
    if isinstance(result, dict):
        return str(result["class_label"])
    raise TypeError(f"Unexpected NewsSentiment result shape: {type(result)}: {result!r}")


def package_versions() -> dict[str, str | None]:
    """Versions of the packages that decide GRU-TSC's predictions, for meta.json."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str | None] = {}
    for name in ("NewsSentiment", "torch", "transformers", "numpy"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def run_split(tsc: object, split: str, root: Path) -> dict | None:
    from sklearn.metrics import cohen_kappa_score, f1_score

    path = root / "rw" / f"{split}.jsonl"
    if not path.exists():
        print(f"{path} not found. Run scripts/01_download_data.py first.")
        return None
    rows = load_examples(path)
    print(f"\n[{split}] loaded {len(rows)} instances from {path}")

    preds: list[str] = []
    for i, r in enumerate(rows):
        left = r["sentence"][: r["from"]]
        target = r["sentence"][r["from"] : r["to"]]
        right = r["sentence"][r["to"] :]
        preds.append(infer_one(tsc, left, target, right))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(rows)}")

    y_true = [r["label"] for r in rows]
    y_pred = [LABEL_MAP[p] for p in preds]
    metrics = {
        "n": len(rows),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_pos_neg": float(
            f1_score(y_true, y_pred, labels=[-1, 1], average="macro", zero_division=0)
        ),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "cohen_kappa_vs_gold": float(cohen_kappa_score(y_true, y_pred)),
    }
    if split == "devtest":
        metrics["published_reference_f1m"] = PUBLISHED_F1M_DEVTEST

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path("results/runs") / f"grutsc_{split}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sentence_id", "mention", "y_true", "y_pred"])
        for r, p in zip(rows, preds):
            w.writerow([r["sentence_id"], r["mention"], INV_LABEL_MAP[r["label"]], p])
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "condition": f"grutsc_{split}",
                "family": "published_reference",
                "model": "NewsSentiment TargetSentimentClassifier (GRU-TSC)",
                "subset": "rw",
                "split": split,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": git_commit(),
                "python": sys.version.split()[0],
                "packages": package_versions(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"[{split}] run written to {run_dir}")
    return metrics


def main() -> int:
    from NewsSentiment import TargetSentimentClassifier  # heavy import, keep in main

    root = Path(os.environ.get("BT_DATA_ROOT", "data/raw/NewsMTSC"))
    tsc = TargetSentimentClassifier()

    results = {split: run_split(tsc, split, root) for split in SPLITS}
    if any(m is None for m in results.values()):
        return 1

    devtest_f1m = results["devtest"]["f1_macro"] * 100
    print(
        f"\ndevtest macro F1 = {devtest_f1m:.1f} vs published {PUBLISHED_F1M_DEVTEST}. "
        "Within about a point means the pipeline reproduces the paper; the test-split "
        "run is the reference row for the seven-condition table."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Condition 1: VADER sentence-level baseline on test-rw. The citable floor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bt_eval.baselines import vader_predict
from bt_eval.data import INV_LABEL_MAP, load_newsmtsc
from bt_eval.metrics import summarize
from bt_eval.runs import new_run, write_run


def main() -> int:
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    subset, split = cfg["data"]["subset"], cfg["data"]["eval_split"]
    pos, neg = cfg["vader"]["pos_threshold"], cfg["vader"]["neg_threshold"]

    examples = load_newsmtsc(subset=subset, split=split)
    preds = [vader_predict(e, pos_threshold=pos, neg_threshold=neg) for e in examples]
    truths = [e.label for e in examples]

    run_dir = new_run("vader_sentence")
    predictions = pd.DataFrame(
        {
            "sentence_id": [e.sentence_id for e in examples],
            "mention": [e.mention for e in examples],
            "y_true": [INV_LABEL_MAP[t] for t in truths],
            "y_pred": [INV_LABEL_MAP[p] for p in preds],
        }
    )
    metrics = summarize(truths, preds)
    write_run(
        run_dir,
        predictions,
        meta={
            "condition": "vader_sentence",
            "family": "lexicon",
            "model": "VADER (Hutto & Gilbert 2014), sentence-level, unmodified",
            "subset": subset,
            "split": split,
            "thresholds": {"pos": pos, "neg": neg},
            "seed": cfg["seed"],
        },
        metrics=metrics,
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
    print(f"\nRun written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

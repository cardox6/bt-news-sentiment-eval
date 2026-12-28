"""Redraw the five few-shot examples and check them against the pinned file.

    uv run python scripts/11_fewshot_draw.py

Reconstruction, written 2026-12-28. The code that drew the examples in July 2026
was not committed; this script follows the procedure in prompts/README.md and
arrives at the same five examples in the same order.

The draw, from rw/train.jsonl in file order, with one random.Random(42):
    1. one example per class, in the order negative, neutral, positive
    2. two more, uniformly from the remaining instances
    3. one shuffle of the five

Reads prompts/fewshot_k5.jsonl and never writes to it. Exits 1 on any difference.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from bt_eval.data import INV_LABEL_MAP, Example, load_newsmtsc

SEED = 42
CLASS_ORDER = ("negative", "neutral", "positive")
PINNED = REPO / "prompts" / "fewshot_k5.jsonl"


def draw(train: list[Example]) -> list[Example]:
    rng = random.Random(SEED)
    picked = [
        rng.choice([i for i, e in enumerate(train) if INV_LABEL_MAP[e.label] == label])
        for label in CLASS_ORDER
    ]
    picked += rng.sample([i for i in range(len(train)) if i not in picked], 2)
    rng.shuffle(picked)
    return [train[i] for i in picked]


def main() -> int:
    drawn = [
        {"sentence_id": e.sentence_id, "sentence": e.sentence, "mention": e.mention,
         "label": INV_LABEL_MAP[e.label]}
        for e in draw(load_newsmtsc("rw", "train"))
    ]
    lines = PINNED.read_text(encoding="utf-8").splitlines()
    pinned = [json.loads(line) for line in lines if line.strip()]
    for e in drawn:
        print(f"  {e['label']:8s} {e['mention']}  ({e['sentence_id']})")
    if drawn != pinned:
        print(f"The draw DIFFERS from prompts/{PINNED.name}.")
        return 1
    print(f"The draw matches prompts/{PINNED.name}: same examples, same order.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""EDA + schema check. Writes results/eda.json, prints the numbers the
Methodology chapter cites. Expected for rw: train 8,739 instances; dev 343/320
sentences; test 803/747; devtest 1,146/1,067 (= dev + test exactly)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bt_eval.data import INV_LABEL_MAP, VALID_SPLITS, VALID_SUBSETS, data_root, load_newsmtsc


def main() -> int:
    report: dict = {"data_root": data_root().as_posix()}  # same text on every OS
    for subset in VALID_SUBSETS:
        for split in VALID_SPLITS:
            try:
                examples = load_newsmtsc(subset=subset, split=split)
            except FileNotFoundError:
                continue
            labels = Counter(INV_LABEL_MAP[e.label] for e in examples)
            sentences = {e.sentence for e in examples}
            per_sentence = Counter(e.sentence for e in examples)
            multi_target = sum(1 for _, c in per_sentence.items() if c > 1)
            report[f"{subset}/{split}"] = {
                "instances": len(examples),
                "unique_sentences": len(sentences),
                "multi_target_sentences": multi_target,
                "label_distribution": dict(labels),
                "avg_sentence_chars": round(
                    sum(len(s) for s in sentences) / max(len(sentences), 1), 1
                ),
            }
    if len(report) == 1:
        print("No splits found. Run scripts/01_download_data.py first.")
        return 1
    out = Path("results/eda.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

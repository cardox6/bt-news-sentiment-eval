"""Error analysis: the test instances that every modern condition labels wrongly.

    uv run python scripts/08_error_analysis.py

Added 2026-12-18, after the analysis fixed on 2026-08-04, so it is exploratory and not
one of the comparisons fixed in advance. It reads only committed files:

    results/analysis/predictions_grid.csv   one row per test instance, from 06_analysis.py
    results/error_analysis/coding.csv       the hand-coded error type of each selected instance

An instance is selected when every modern condition (the two fine-tuned transformers,
the GRU-TSC reference and the four LLM conditions) gives a label that differs from the
gold label. VADER is left out because it ignores the target. The script stops if
coding.csv does not cover exactly the selected instances, so a change in either file
cannot pass unnoticed. results/error_analysis/README.md defines the error types.

Writes, next to the coding and outside results/analysis/ (07_figures.py lists every CSV
there as a figure source):

    results/error_analysis/instances.csv  the selected instances with every label
    results/error_analysis/summary.csv    the counts reported in the thesis
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GRID = REPO / "results" / "analysis" / "predictions_grid.csv"
CODING = REPO / "results" / "error_analysis" / "coding.csv"
OUT_INSTANCES = REPO / "results" / "error_analysis" / "instances.csv"
OUT_SUMMARY = REPO / "results" / "error_analysis" / "summary.csv"

MODERN = ["ft_roberta", "ft_distilbert", "grutsc_test", "gpt_zeroshot", "gpt_fewshot5",
          "claude_zeroshot", "claude_fewshot5"]
ALL_CONDITIONS = ["vader_sentence", *MODERN]
ERROR_TYPES = ["implied_by_event", "words_about_others", "framing", "neutral_attribution",
               "extraction"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    grid = read_csv(GRID)
    selected = [r for r in grid if all(r[c] != r["y_true"] for c in MODERN)]
    selected_ids = {r["sentence_id"] for r in selected}

    coding = {r["sentence_id"]: r["error_type"] for r in read_csv(CODING)}
    if set(coding) != selected_ids:
        raise SystemExit(
            f"coding.csv does not match the selected instances: "
            f"{len(selected_ids - set(coding))} selected but not coded, "
            f"{len(set(coding) - selected_ids)} coded but not selected"
        )
    unknown = sorted(set(coding.values()) - set(ERROR_TYPES))
    if unknown:
        raise SystemExit(f"unknown error types in coding.csv: {unknown}")

    write_csv(
        OUT_INSTANCES,
        ["sentence_id", "y_true", *ALL_CONDITIONS, "multi_target_sentence", "error_type"],
        [[r["sentence_id"], r["y_true"], *(r[c] for c in ALL_CONDITIONS),
          r["multi_target_sentence"], coding[r["sentence_id"]]] for r in selected],
    )

    gold = Counter(r["y_true"] for r in selected)
    types = Counter(coding.values())
    summary: list[list[object]] = [["instances", "all", len(selected)]]
    summary += [["gold_label", label, gold[label]] for label in ("positive", "neutral", "negative")]
    summary += [["error_type", t, types[t]] for t in ERROR_TYPES]
    summary.append(["all_modern_neutral", "all",
                    sum(all(r[c] == "neutral" for c in MODERN) for r in selected)])
    for c in ALL_CONDITIONS:
        # On these instances every gold label is positive or negative, so a wrong
        # positive or negative answer is the opposite polarity.
        correct = sum(r[c] == r["y_true"] for r in selected)
        neutral = sum(r[c] == "neutral" and r["y_true"] != "neutral" for r in selected)
        summary.append(["correct_answers", c, correct])
        summary.append(["neutral_answers", c, neutral])
        summary.append(["wrong_polar_answers", c, len(selected) - correct - neutral])
    write_csv(OUT_SUMMARY, ["measure", "group", "value"], summary)

    print(f"{len(selected)} instances selected; "
          + ", ".join(f"{t}: {types[t]}" for t in ERROR_TYPES))


if __name__ == "__main__":
    main()

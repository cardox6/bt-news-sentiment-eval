"""Check the LLM prices and token counts against the providers' billing records.

    uv run python scripts/12_billing_check.py

Added 2026-12-28. Sums the tokens of every committed LLM run per UTC day, without
cached answers, and compares them with evidence/billing/:

    openai_costs.csv      tokens times price must equal the dollars charged
    anthropic_tokens.csv  token counts must match; on 2026-08-03 the export must hold
                          exactly 381 input and 12 output tokens more than the runs

2026-07-29 has no committed runs, so the check skips it. The GPT price comes from
06_analysis.py, so a wrong price there fails this check. Reads committed files only,
writes nothing, and exits 1 on a mismatch. evidence/billing/README.md has the details.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results" / "runs"
BILLING = REPO / "evidence" / "billing"
GPT, CLAUDE = "gpt-5.6-terra", "claude-sonnet-5"

NO_COMMITTED_RUNS = {"2026-07-29"}      # smoke tests only, removed in commit 3402925
KNOWN_GAP = {"2026-08-03": (381, 12)}   # tokens in / out; asserted exactly, not a tolerance


def prices() -> dict[str, tuple[float, float]]:
    """PRICES_BILLED from 06_analysis.py, whose file name cannot be imported the usual way."""
    spec = importlib.util.spec_from_file_location("analysis_06", REPO / "scripts/06_analysis.py")
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load scripts/06_analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PRICES_BILLED


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_tokens() -> dict[tuple[str, str], tuple[int, int]]:
    """(day, model) -> tokens in and out that the runs sent to the API."""
    totals: dict[tuple[str, str], tuple[int, int]] = {}
    for meta_file in sorted(RUNS.glob("*/meta.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("model") not in (GPT, CLAUDE):
            continue
        stamp = meta_file.parent.name.rsplit("_", 1)[1]        # 20260803T142800Z
        key = (f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}", meta["model"])
        calls_file = meta_file.parent / "calls.csv"
        if calls_file.exists():
            sent = [c for c in read(calls_file) if c["cache_hit"] == "0"]
            t_in = sum(int(c["tokens_in"]) for c in sent)
            t_out = sum(int(c["tokens_out"]) for c in sent)
        else:                                                  # stability passes bypass the cache
            t_in, t_out = meta["tokens_in_total"], meta["tokens_out_total"]
        before = totals.get(key, (0, 0))
        totals[key] = (before[0] + t_in, before[1] + t_out)
    return totals


def main() -> int:
    tokens = run_tokens()
    p_in, p_out = prices()[GPT]
    unbilled = set(tokens)
    ok = True

    print("OpenAI, dollars")
    for row in read(BILLING / "openai_costs.csv"):
        day, charged = row["date_utc"], float(row["amount_usd"])
        unbilled.discard((day, GPT))
        if day in NO_COMMITTED_RUNS and (day, GPT) not in tokens:
            print(f"  {day}  skipped: no committed runs")
            continue
        t_in, t_out = tokens.get((day, GPT), (0, 0))
        computed = round((t_in * p_in + t_out * p_out) / 1e6, 6)
        match = computed == round(charged, 6)
        ok &= match
        print(f"  {day}  runs {computed:.6f}  export {charged:.6f}  {'ok' if match else 'MISMATCH'}")

    print("Anthropic, tokens in / out")
    for row in read(BILLING / "anthropic_tokens.csv"):
        day = row["date_utc"]
        unbilled.discard((day, row["model"]))
        if day in NO_COMMITTED_RUNS and (day, row["model"]) not in tokens:
            print(f"  {day}  skipped: no committed runs")
            continue
        exported = (int(row["input_tokens"]), int(row["output_tokens"]))
        t_in, t_out = tokens.get((day, row["model"]), (0, 0))
        gap = (exported[0] - t_in, exported[1] - t_out)
        match = gap == KNOWN_GAP.get(day, (0, 0))
        ok &= match
        note = f"  (known gap {gap[0]} / {gap[1]})" if match and gap != (0, 0) else ""
        print(f"  {day}  runs {t_in} / {t_out}  export {exported[0]} / {exported[1]}  "
              f"{'ok' if match else 'MISMATCH'}{note}")

    for day, model in sorted(unbilled):
        ok = False
        print(f"  {day}  {model}: runs without a billing record")
    print("Billing check passed." if ok else "Billing check FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

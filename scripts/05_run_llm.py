"""Conditions 4-7: run one LLM condition on dev or test.

Development happens on dev (343 instances); test (803) is touched once per
condition, after the prompt freeze. The --frozen flag is the speed bump that
enforces the second half of that sentence.

Usage:
    uv run python scripts/05_run_llm.py --provider anthropic --shots 5 --split dev --limit 25 --dry-run
    uv run python scripts/05_run_llm.py --provider openai --shots 0 --split test --frozen

Model checkpoint IDs come from configs/base.yaml and must be pinned (not
TBD-at-phase-2) before any live call. API keys load from .env.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bt_eval.data import INV_LABEL_MAP, load_newsmtsc
from bt_eval.llm import annotate, load_exemplars, load_template
from bt_eval.metrics import summarize
from bt_eval.runs import new_run, write_run

FAMILY = {"openai": "gpt", "anthropic": "claude"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=["openai", "anthropic"])
    parser.add_argument("--shots", required=True, type=int, choices=[0, 5])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N instances (prompt development)")
    parser.add_argument("--dry-run", action="store_true",
                        help="build prompts, no API calls, all-neutral output")
    parser.add_argument("--frozen", action="store_true",
                        help="required for --split test: confirms the prompt is frozen")
    args = parser.parse_args()

    if args.split == "test" and not args.frozen:
        print("test is touched once per condition, after the freeze. "
              "Pass --frozen to confirm, or develop on --split dev.")
        return 1

    load_dotenv()
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    llm_cfg = cfg["llm"]
    model_id = llm_cfg["openai_model" if args.provider == "openai" else "anthropic_model"]
    if not args.dry_run and "TBD" in model_id:
        print(f"Model id for {args.provider} is still {model_id!r}. "
              "Pin the checkpoint in configs/base.yaml before live runs.")
        return 1

    template_path = Path(llm_cfg["prompt_template"])
    template = load_template(template_path)
    exemplars = None
    if args.shots > 0:
        fewshot_path = Path(llm_cfg["fewshot_file"])
        exemplars = load_exemplars(fewshot_path, k=args.shots)

    examples = load_newsmtsc(subset=cfg["data"]["subset"], split=args.split)
    if args.limit:
        examples = examples[: args.limit]
    print(f"{len(examples)} instances from {args.split}, model {model_id}, shots {args.shots}"
          f"{' (dry run)' if args.dry_run else ''}")

    preds, calls = annotate(
        examples,
        provider=args.provider,
        model_id=model_id,
        template=template,
        exemplars=exemplars,
        max_output_tokens=int(llm_cfg.get("max_output_tokens", 32)),
        dry_run=args.dry_run,
    )

    shots_tag = "zeroshot" if args.shots == 0 else f"fewshot{args.shots}"
    condition = f"{FAMILY[args.provider]}_{shots_tag}"
    run_name = condition if args.split == "test" else f"{condition}_{args.split}"
    if args.dry_run:
        run_name += "_dryrun"

    truths = [e.label for e in examples]
    run_dir = new_run(run_name)
    predictions = pd.DataFrame(
        {
            "sentence_id": [e.sentence_id for e in examples],
            "mention": [e.mention for e in examples],
            "y_true": [INV_LABEL_MAP[t] for t in truths],
            "y_pred": [INV_LABEL_MAP[p] for p in preds],
        }
    )
    metrics = summarize(truths, preds)
    meta = {
        "condition": condition,
        "family": "llm",
        "provider": args.provider,
        "model": model_id,
        "subset": cfg["data"]["subset"],
        "split": args.split,
        "shots": args.shots,
        "n": len(examples),
        "limit": args.limit,
        "dry_run": args.dry_run,
        "temperature": llm_cfg["temperature"],
        "max_output_tokens": int(llm_cfg.get("max_output_tokens", 32)),
        "prompt_template": {"file": str(template_path), "sha256": sha256_file(template_path)},
        "fewshot": ({"file": str(llm_cfg["fewshot_file"]), "sha256": sha256_file(Path(llm_cfg["fewshot_file"]))}
                    if args.shots > 0 else None),
        "seed": cfg["seed"],
        "tokens_in_total": sum(c.tokens_in for c in calls),
        "tokens_out_total": sum(c.tokens_out for c in calls),
        "cache_hits": sum(c.cache_hit for c in calls),
        "parse_failures": sum(1 for c in calls if not c.parse_ok),
        "latency_ms_values": "per-call in calls.csv",
    }
    write_run(run_dir, predictions, meta=meta, metrics=metrics)
    with (run_dir / "calls.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence_id", "prompt_sha256", "cache_hit", "latency_ms",
                         "tokens_in", "tokens_out", "parse_ok", "label"])
        for c in calls:
            writer.writerow([c.sentence_id, c.prompt_sha256, c.cache_hit, c.latency_ms,
                             c.tokens_in, c.tokens_out, c.parse_ok, c.label])

    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
    if meta["parse_failures"]:
        print(f"parse failures: {meta['parse_failures']} (see calls.csv)")
    print(f"\nRun written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

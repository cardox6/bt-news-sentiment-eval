"""Statistical analysis, fixed in advance, over the committed test runs.

Fixed on 2026-08-04, before any interval was computed. The set below was
fixed against the research questions, not against the results.

Estimation: 95% bootstrap confidence intervals for Cohen's kappa and macro F1,
every test condition. Sentence-cluster bootstrap: the 747 test sentences are
resampled with replacement, each drawn sentence bringing all of its instances,
because instances within a sentence are not independent. B = 10,000, seed 42,
percentile intervals. Instance-level resampling is reported once as a
robustness check.

H1 band reads: each LLM condition's kappa interval against the published
expert bands (kappa_C = 0.72 on all examples, 0.93 on consolidated ones),
treated as fixed constants; no per-rater data exists to resample them.

Paired differences (kappa and macro F1), six, each tied to its question:
    ft_roberta   - grutsc_test      RQ4    gpt_fewshot5 - grutsc_test     RQ4
    ft_roberta   - gpt_fewshot5     RQ3    gpt_fewshot5 - gpt_zeroshot    RQ2
    claude_fewshot5 - claude_zeroshot  RQ2
    gpt_zeroshot    - claude_zeroshot  RQ2 (family difference)
Multiplicity: six differences fixed in advance, count stated openly, no
correction; borderline exclusions of zero are interpreted with restraint.
Anything beyond this list is exploratory and must be labeled as such.

The plan did not rank the two metrics. Kappa is primary and macro F1 secondary
since 2026-12-28 (see src/bt_eval/metrics.py).

Also produced, descriptive only: the single- vs multi-target slice, the
per-instance prediction grid for the qualitative pass, and the H2 cost table.

Outputs land in results/analysis/ (committed evidence).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bt_eval.data import LABEL_MAP, load_newsmtsc
from bt_eval.runs import git_commit

B = 10_000
SEED = 42
RUNS = Path("results/runs")
OUT = Path("results/analysis")

CONDITIONS = [
    "vader_sentence", "ft_distilbert", "ft_roberta", "grutsc_test",
    "gpt_zeroshot", "gpt_fewshot5", "claude_zeroshot", "claude_fewshot5",
]
DIFFERENCES = [  # (a, b, research question) -> CI of metric(a) - metric(b)
    ("ft_roberta", "grutsc_test", "RQ4"),
    ("gpt_fewshot5", "grutsc_test", "RQ4"),
    ("ft_roberta", "gpt_fewshot5", "RQ3"),
    ("gpt_fewshot5", "gpt_zeroshot", "RQ2"),
    ("claude_fewshot5", "claude_zeroshot", "RQ2"),
    ("gpt_zeroshot", "claude_zeroshot", "RQ2-family"),
]
LLM_CONDITIONS = ["gpt_zeroshot", "gpt_fewshot5", "claude_zeroshot", "claude_fewshot5"]
BANDS = {"expert_all": 0.72, "expert_consolidated": 0.93}

# Prices per MTok in/out, corrected 2026-12-28 (GPT was entered as $1.25 / $7.50).
# gpt-5.6-terra: $2 / $12, set by OpenAI on 2026-07-30 ($2.50 / $15 before). OpenAI's cost
#   export shows $0.50066 for 2026-08-02 and $1.950768 for 2026-08-03; the tokens of the
#   committed GPT runs give both amounts exactly at this price.
# claude-sonnet-5: $2 / $10, made permanent by Anthropic on 2026-08-10; the $3 / $15 announced
#   for 2026-09-01 never took effect (changelog on anthropic.com/news/claude-sonnet-5).
PRICES_BILLED = {"gpt-5.6-terra": (2.00, 12.00), "claude-sonnet-5": (2.00, 10.00)}


# ---------------------------------------------------------------- loading

def latest_test_runs() -> dict[str, Path]:
    """Newest run folder per condition, test split only, dev and dry runs excluded."""
    found: dict[str, Path] = {}
    for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        meta_file = run_dir / "meta.json"
        if not meta_file.exists() or not (run_dir / "predictions.csv").exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("condition") in CONDITIONS and meta.get("split") == "test" \
                and not meta.get("dry_run"):
            found[meta["condition"]] = run_dir  # sorted() means the last one wins
    missing = [c for c in CONDITIONS if c not in found]
    if missing:
        raise SystemExit(f"No test run folder found for: {missing}")
    return found


def load_aligned(run_dirs: dict[str, Path]) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Predictions for every condition, aligned on one sorted sentence_id order.

    Also verifies the evidence base: every condition must carry the identical
    instance set and identical gold labels, or something is deeply wrong.
    """
    frames = {
        c: pd.read_csv(d / "predictions.csv")
        .assign(sentence_id=lambda f: f["sentence_id"].astype(str))
        .set_index("sentence_id")
        for c, d in run_dirs.items()
    }
    # The first condition is the reference; every other one must match it exactly.
    ids = sorted(frames[CONDITIONS[0]].index)
    y_true = frames[CONDITIONS[0]].loc[ids, "y_true"].map(LABEL_MAP).to_numpy()
    preds: dict[str, np.ndarray] = {}
    for c, df in frames.items():
        if sorted(df.index) != ids:
            raise SystemExit(f"{c}: instance set differs from the other conditions.")
        df = df.loc[ids]
        if not np.array_equal(df["y_true"].map(LABEL_MAP).to_numpy(), y_true):
            raise SystemExit(f"{c}: gold labels differ from the other conditions.")
        preds[c] = df["y_pred"].map(LABEL_MAP).to_numpy()
    return ids, y_true, preds


def sentence_clusters(ids: list[str]) -> list[np.ndarray]:
    """Instance indices grouped by sentence, via the dataset itself."""
    id_to_sentence = {e.sentence_id: e.sentence for e in load_newsmtsc(split="test")}
    groups: dict[str, list[int]] = {}
    for i, sid in enumerate(ids):
        groups.setdefault(id_to_sentence[sid], []).append(i)
    return [np.array(v) for v in groups.values()]


# ---------------------------------------------------------------- fast metrics
# Hand-rolled from the confusion matrix so 10,000 resamples run in seconds.
# Both are validated against sklearn on the full data before the bootstrap runs.

def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    # labels are {-1, 0, 1}; shift to {0, 1, 2} for bincount
    return np.bincount((y_true + 1) * 3 + (y_pred + 1), minlength=9).reshape(3, 3)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = _confusion(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)
    return float(f1.mean())


def kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = _confusion(y_true, y_pred).astype(float)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = float(cm.sum(axis=1) @ cm.sum(axis=0)) / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def validate_fast_metrics(y_true: np.ndarray, preds: dict[str, np.ndarray]) -> None:
    from sklearn.metrics import cohen_kappa_score, f1_score
    for c, y_pred in preds.items():
        ref_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        ref_k = cohen_kappa_score(y_true, y_pred)
        assert abs(macro_f1(y_true, y_pred) - ref_f1) < 1e-12, c
        assert abs(kappa(y_true, y_pred) - ref_k) < 1e-12, c
    print(f"fast metrics validated against sklearn on all {len(preds)} conditions")


# ---------------------------------------------------------------- bootstrap

def bootstrap(y_true: np.ndarray, preds: dict[str, np.ndarray],
              clusters: list[np.ndarray] | None) -> dict[str, np.ndarray]:
    """B resamples; returns per-condition arrays of shape (B, 2) = (macro F1, kappa).

    clusters=None means instance-level resampling (the robustness check);
    otherwise sentences are drawn with replacement and expanded to instances.
    """
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    out = {c: np.empty((B, 2)) for c in preds}
    n_clusters = len(clusters) if clusters is not None else 0
    for b in range(B):
        if clusters is not None:
            draw = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([clusters[j] for j in draw])
        else:
            idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        for c, y_pred in preds.items():
            yp = y_pred[idx]
            out[c][b, 0] = macro_f1(yt, yp)
            out[c][b, 1] = kappa(yt, yp)
    return out


def ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------- main

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    run_dirs = latest_test_runs()
    ids, y_true, preds = load_aligned(run_dirs)
    clusters = sentence_clusters(ids)
    print(f"{len(ids)} instances in {len(clusters)} sentences; "
          f"{sum(1 for c in clusters if len(c) > 1)} sentences carry multiple targets")
    validate_fast_metrics(y_true, preds)

    print(f"cluster bootstrap: B={B}, seed={SEED} ...")
    boot = bootstrap(y_true, preds, clusters)
    print("instance-level robustness bootstrap ...")
    boot_inst = bootstrap(y_true, preds, None)

    # --- per-condition intervals
    rows = []
    for c in CONDITIONS:
        f1_lo, f1_hi = ci(boot[c][:, 0])
        k_lo, k_hi = ci(boot[c][:, 1])
        rows.append({
            "condition": c, "run": run_dirs[c].name,
            "macro_f1": round(macro_f1(y_true, preds[c]), 4),
            "macro_f1_ci_low": round(f1_lo, 4), "macro_f1_ci_high": round(f1_hi, 4),
            "kappa": round(kappa(y_true, preds[c]), 4),
            "kappa_ci_low": round(k_lo, 4), "kappa_ci_high": round(k_hi, 4),
        })
    pd.DataFrame(rows).to_csv(OUT / "cis_per_condition.csv", index=False)

    # --- paired differences fixed in advance
    rows = []
    for a, b_, rq in DIFFERENCES:
        for m, name in ((0, "macro_f1"), (1, "kappa")):
            deltas = boot[a][:, m] - boot[b_][:, m]
            lo, hi = ci(deltas)
            point = (macro_f1 if m == 0 else kappa)(y_true, preds[a]) \
                - (macro_f1 if m == 0 else kappa)(y_true, preds[b_])
            rows.append({
                "comparison": f"{a} - {b_}", "question": rq, "metric": name,
                "point": round(point, 4),
                "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                "excludes_zero": bool(lo > 0 or hi < 0),
            })
    pd.DataFrame(rows).to_csv(OUT / "differences.csv", index=False)

    # --- robustness: same differences under instance-level resampling
    rows = []
    for a, b_, rq in DIFFERENCES:
        for m, name in ((0, "macro_f1"), (1, "kappa")):
            lo, hi = ci(boot_inst[a][:, m] - boot_inst[b_][:, m])
            rows.append({"comparison": f"{a} - {b_}", "metric": name,
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    pd.DataFrame(rows).to_csv(OUT / "robustness_instance_level.csv", index=False)

    # --- H1 band reads
    rows = []
    for c in LLM_CONDITIONS:
        k_lo, k_hi = ci(boot[c][:, 1])
        for band, value in BANDS.items():
            rows.append({
                "condition": c, "band": band, "band_kappa": value,
                "kappa": round(kappa(y_true, preds[c]), 4),
                "ci_low": round(k_lo, 4), "ci_high": round(k_hi, 4),
                "position": ("band_inside_ci" if k_lo <= value <= k_hi
                             else "ci_above_band" if k_lo > value else "ci_below_band"),
            })
    pd.DataFrame(rows).to_csv(OUT / "band_reads.csv", index=False)

    # --- single- vs multi-target slice (descriptive)
    mt_mask = np.zeros(len(ids), dtype=bool)
    for cluster in clusters:
        if len(cluster) > 1:
            mt_mask[cluster] = True
    rows = []
    for c in CONDITIONS:
        for label, mask in (("single_target", ~mt_mask), ("multi_target", mt_mask)):
            rows.append({
                "condition": c, "subset": label, "n": int(mask.sum()),
                "macro_f1": round(macro_f1(y_true[mask], preds[c][mask]), 4),
                "kappa": round(kappa(y_true[mask], preds[c][mask]), 4),
                "accuracy": round(float((preds[c][mask] == y_true[mask]).mean()), 4),
            })
    pd.DataFrame(rows).to_csv(OUT / "target_slice.csv", index=False)

    # --- per-instance grid for the qualitative pass
    inv = {v: k for k, v in LABEL_MAP.items()}
    grid = pd.DataFrame({"sentence_id": ids, "y_true": [inv[v] for v in y_true]})
    for c in CONDITIONS:
        grid[c] = [inv[v] for v in preds[c]]
    correct = np.stack([preds[c] == y_true for c in CONDITIONS])
    grid["n_conditions_correct"] = correct.sum(axis=0)
    grid["multi_target_sentence"] = mt_mask
    grid.to_csv(OUT / "predictions_grid.csv", index=False)

    # --- H2 cost table
    rows = []
    for c in LLM_CONDITIONS:
        meta = json.loads((run_dirs[c] / "meta.json").read_text(encoding="utf-8"))
        model = meta["model"]
        t_in, t_out = meta["tokens_in_total"], meta["tokens_out_total"]
        p_in, p_out = PRICES_BILLED[model]
        usd = t_in / 1e6 * p_in + t_out / 1e6 * p_out
        calls = pd.read_csv(run_dirs[c] / "calls.csv")
        lat = calls.loc[calls["cache_hit"] == 0, "latency_ms"].dropna()
        rows.append({
            "condition": c, "model": model, "n": len(ids),
            "tokens_in": t_in, "tokens_out": t_out,
            "usd_billed": round(usd, 4), "usd_per_1k_billed": round(usd / len(ids) * 1000, 4),
            "latency_ms_p50": float(lat.quantile(0.50)), "latency_ms_p95": float(lat.quantile(0.95)),
        })
    for c in ("ft_distilbert", "ft_roberta"):
        meta = json.loads((run_dirs[c] / "meta.json").read_text(encoding="utf-8"))
        rows.append({
            "condition": c, "model": meta.get("model"), "n": len(ids),
            "gpu_seconds_train": meta.get("gpu_seconds_train"),
            "usd_billed": 0.0, "usd_per_1k_billed": 0.0,
            "note": "Colab free tier; marginal cost zero, GPU-seconds reported for H2",
        })
    for c in ("vader_sentence", "grutsc_test"):
        rows.append({"condition": c, "n": len(ids), "usd_billed": 0.0,
                     "usd_per_1k_billed": 0.0, "note": "local CPU, negligible"})
    pd.DataFrame(rows).to_csv(OUT / "cost_table.csv", index=False)

    # --- provenance
    (OUT / "analysis_meta.json").write_text(json.dumps({
        "fixed_in_advance": "2026-08-04, comparisons fixed before intervals were computed",
        "B": B, "seed": SEED, "method": "sentence-cluster bootstrap, percentile 95% CIs",
        "robustness": "instance-level resampling, same B and seed",
        "multiplicity": "six differences fixed in advance, no correction, count stated",
        "runs": {c: d.name for c, d in run_dirs.items()},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
    }, indent=2), encoding="utf-8")

    # --- readable summary
    print("\n=== per-condition 95% CIs (macro F1 | kappa) ===")
    for r in pd.read_csv(OUT / "cis_per_condition.csv").itertuples():
        print(f"{r.condition:18s} {r.macro_f1:.4f} [{r.macro_f1_ci_low:.4f}, {r.macro_f1_ci_high:.4f}]"
              f" | {r.kappa:.4f} [{r.kappa_ci_low:.4f}, {r.kappa_ci_high:.4f}]")
    print("\n=== differences fixed in advance ===")
    for r in pd.read_csv(OUT / "differences.csv").itertuples():
        mark = "EXCLUDES 0" if r.excludes_zero else "contains 0"
        print(f"{r.comparison:35s} {r.metric:8s} {r.point:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]  {mark}")
    print("\n=== H1 band reads (kappa) ===")
    for r in pd.read_csv(OUT / "band_reads.csv").itertuples():
        print(f"{r.condition:18s} vs {r.band:20s} ({r.band_kappa}): {r.position}")
    print(f"\nOutputs written to {OUT}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

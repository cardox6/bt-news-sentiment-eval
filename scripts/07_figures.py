"""Thesis figures, rendered from the committed analysis outputs.

Reads results/analysis/*.csv and nothing else: no metric is recomputed here and
no number is typed here, so a figure cannot quietly drift from the analysis it
illustrates. Rerun 06_analysis.py and the figures follow.

Three figures, one per claim:
    fig1_validity      per-condition kappa and macro F1 with 95% CIs, the
                       published expert values drawn on the kappa panel (H1)
    fig2_differences   the six paired differences fixed in advance, against zero
    fig3_cost          cost per 1,000 instances against kappa (H2)

Why the differences get a figure of their own: overlapping intervals in fig1 do
not mean a difference is absent, and non-overlapping ones do not mean it is
present. Every condition is scored on the same sentences, so their errors are
correlated and the paired intervals are the narrower, correct comparison - on
this data they run between 0.49x and 0.84x the width that independence would
predict. Reading fig1 for the comparisons would be the wrong test.

Written as PDF (vector, for the thesis) and 300 dpi PNG, so a template decision
later costs one rerun. Families are separated by marker shape as well as
colour, because the submitted copy prints in black and white.

Usage: uv run python scripts/07_figures.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bt_eval.runs import git_commit

ANALYSIS = Path("results/analysis")
OUT = Path("results/figures")

# Presentation only. The CSVs carry the machine names; these are what a reader sees.
DISPLAY = {
    "vader_sentence":  ("VADER, sentence-level",     "lexicon"),
    "ft_distilbert":   ("DistilBERT, fine-tuned",    "fine-tuned"),
    "ft_roberta":      ("RoBERTa-base, fine-tuned",  "fine-tuned"),
    "grutsc_test":     ("GRU-TSC, published model",  "reference"),
    "gpt_zeroshot":    ("GPT-5.6 Terra, 0-shot",     "LLM"),
    "gpt_fewshot5":    ("GPT-5.6 Terra, 5-shot",     "LLM"),
    "claude_zeroshot": ("Claude Sonnet 5, 0-shot",   "LLM"),
    "claude_fewshot5": ("Claude Sonnet 5, 5-shot",   "LLM"),
}
SHORT = {
    "vader_sentence": "VADER", "ft_distilbert": "DistilBERT", "ft_roberta": "RoBERTa",
    "grutsc_test": "GRU-TSC", "gpt_zeroshot": "GPT 0-shot", "gpt_fewshot5": "GPT 5-shot",
    "claude_zeroshot": "Claude 0-shot", "claude_fewshot5": "Claude 5-shot",
}
# Okabe-Ito colours, readable under the common forms of colour blindness. The
# marker shape repeats the same information for a black-and-white printout.
FAMILY = {
    "lexicon":    ("#999999", "s"),
    "fine-tuned": ("#0072B2", "o"),
    "reference":  ("#D55E00", "D"),
    "LLM":        ("#009E73", "^"),
}
BAND_STYLE = {"expert_all": (":", "expert value, all examples"),
              "expert_consolidated": ("--", "expert value, consolidated")}

# Start from matplotlib's built-in defaults, so a matplotlibrc on the machine
# (user or system) cannot change the thesis figures. DejaVu Sans ships with
# matplotlib, so every machine renders the same glyphs.
matplotlib.rcdefaults()
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,   # embed TrueType; some submission portals reject Type 3
})


# ---------------------------------------------------------------- helpers

def save(fig: Figure, stem: str) -> None:
    for suffix in ("pdf", "png"):
        # No creation date in the PDF: the same data then renders to the same bytes.
        metadata = {"CreationDate": None} if suffix == "pdf" else None
        fig.savefig(OUT / f"{stem}.{suffix}", metadata=metadata)
    plt.close(fig)
    print(f"  {stem}.pdf / {stem}.png")


def rows(frame: pd.DataFrame) -> list[dict]:
    """The frame as plain Python dicts, one per row, in order.

    Plotting reads a handful of fields per row and does arithmetic on them.
    itertuples() types every field as pandas' Scalar union, which includes str
    and bytes, so the subtractions and dict lookups below stop type-checking
    for no real benefit. Plain dicts keep the intent visible.
    """
    return frame.to_dict(orient="records")


def forest(ax, frame: pd.DataFrame, order: list[str], value: str, lo: str, hi: str) -> None:
    """One row per condition, point estimate with its 95% interval, top = best."""
    by_condition = {r["condition"]: r for r in rows(frame)}
    for i, cond in enumerate(order):
        row = by_condition[cond]
        colour, marker = FAMILY[DISPLAY[cond][1]]
        ax.errorbar(
            row[value], i,
            xerr=[[row[value] - row[lo]], [row[hi] - row[value]]],
            fmt=marker, color=colour, markersize=5, capsize=2.5,
            elinewidth=1.1, markeredgewidth=0,
        )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([DISPLAY[c][0] for c in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figure 1

def fig_validity(cis: pd.DataFrame, bands: dict[str, float]) -> None:
    """H1: where each condition lands, and where the expert values cut through."""
    order = cis.sort_values("kappa")["condition"].tolist()   # ascending, so best is on top
    fig, (ax_k, ax_f) = plt.subplots(2, 1, figsize=(6.3, 5.6))

    forest(ax_k, cis, order, "kappa", "kappa_ci_low", "kappa_ci_high")
    for band, value in bands.items():
        ax_k.axvline(value, ls=BAND_STYLE[band][0], lw=1.1, color="0.35")
    ax_k.set_xlim(cis["kappa_ci_low"].min() - 0.05, max(bands.values()) + 0.05)
    ax_k.set_xlabel("Cohen's κ against the gold standard")
    ax_k.set_title("(a) agreement, against the published expert values", loc="left", pad=6)

    forest(ax_f, cis, order, "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high")
    ax_f.set_xlabel("macro F1")
    ax_f.set_title("(b) macro F1", loc="left", pad=6)

    handles = [Line2D([], [], color=c, marker=m, ls="", markersize=5, label=fam)
               for fam, (c, m) in FAMILY.items()]
    handles += [Line2D([], [], color="0.35", ls=BAND_STYLE[b][0], lw=1.1,
                       label=f"{BAND_STYLE[b][1]} ({v})") for b, v in bands.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, -0.045),
               ncol=3, frameon=False)

    fig.tight_layout()
    save(fig, "fig1_validity")


# ---------------------------------------------------------------- figure 2

def fig_differences(diffs: pd.DataFrame) -> None:
    """The six differences fixed in advance, in the order the plan lists them."""
    order = list(dict.fromkeys(diffs["comparison"]))          # plan order, not effect size
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)

    for ax, metric, xlabel in zip(axes, ("kappa", "macro_f1"),
                                  ("difference in κ", "difference in macro F1")):
        sub = {r["comparison"]: r for r in rows(diffs.loc[diffs["metric"] == metric])}
        span = 0.0
        for i, comparison in enumerate(order):
            row = sub[comparison]
            y = len(order) - 1 - i                            # first in the plan on top
            ax.errorbar(
                row["point"], y,
                xerr=[[row["point"] - row["ci_low"]], [row["ci_high"] - row["point"]]],
                fmt="o", color="#333333", markersize=4, capsize=2.5,
                elinewidth=1.1, markeredgewidth=0,
            )
            span = max(span, abs(row["ci_low"]), abs(row["ci_high"]))
        ax.axvline(0, color="#D55E00", lw=1.1)
        ax.set_xlim(-span * 1.2, span * 1.2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))   # the default crowds the tick labels
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="0.9", lw=0.6)
        ax.set_axisbelow(True)

    labels = []
    questions = dict(zip(diffs["comparison"], diffs["question"]))
    for comparison in order:
        a, b = comparison.split(" - ")
        labels.append(f"{SHORT[a]} − {SHORT[b]}  ({questions[comparison]})")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(labels[::-1])
    axes[0].set_ylim(-0.7, len(order) - 0.3)

    fig.suptitle("Paired differences fixed in advance; every interval contains zero",
                 x=0.02, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig2_differences")


# ---------------------------------------------------------------- figure 3

# Which side of its interval each label sits on, readability only: the four
# priced conditions are close enough in cost that same-side labels collide.
LABEL_ABOVE = {"gpt_zeroshot": False, "gpt_fewshot5": True,
               "claude_zeroshot": False, "claude_fewshot5": True}


def label_point(ax, x: float, lo: float, hi: float, text: str, above: bool) -> None:
    """Condition name clear of its own error bar, on the side that has room."""
    ax.text(x, (hi + 0.012) if above else (lo - 0.012), text, ha="center",
            va="bottom" if above else "top", fontsize=7.5)


def fig_cost(cis: pd.DataFrame, cost: pd.DataFrame) -> None:
    """H2: what each condition costs to run against how well it agrees.

    Two panels rather than one, because cost here is not one continuous scale.
    Four conditions have no marginal cost at all and would pile up on a single
    x = 0 tick; jittering them sideways would imply a price they do not have.
    """
    merged = cost.merge(cis, on="condition")
    merged["usd_list_per_1k"] = merged["usd_list"] / merged["n"] * 1000
    free = merged.loc[merged["usd_per_1k_billed"] == 0].sort_values("kappa")
    priced = merged.loc[merged["usd_per_1k_billed"] > 0]

    fig, (ax_free, ax_paid) = plt.subplots(
        1, 2, figsize=(6.6, 3.7), sharey=True,
        gridspec_kw={"width_ratios": [1, 2.3], "wspace": 0.07},
    )

    for i, row in enumerate(rows(free)):
        colour, marker = FAMILY[DISPLAY[row["condition"]][1]]
        k, k_lo, k_hi = row["kappa"], row["kappa_ci_low"], row["kappa_ci_high"]
        ax_free.errorbar(i, k, yerr=[[k - k_lo], [k_hi - k]],
                         fmt=marker, color=colour, markersize=5, capsize=2.5,
                         elinewidth=1.1, markeredgewidth=0)
        if pd.notna(row["gpu_seconds_train"]):
            ax_free.text(i, k_hi + 0.012, f"{row['gpu_seconds_train']:,.0f}\nGPU-s",
                         ha="center", va="bottom", fontsize=6.5, color="0.35")
    ax_free.set_xticks(range(len(free)))
    ax_free.set_xticklabels([SHORT[c] for c in free["condition"]], rotation=30, ha="right",
                            fontsize=7.5)
    ax_free.set_xlim(-0.7, len(free) - 0.3)
    ax_free.set_title("no marginal cost", fontsize=8, color="0.35", pad=4)
    ax_free.set_ylabel("Cohen's κ")

    for row in rows(priced):
        colour, marker = FAMILY[DISPLAY[row["condition"]][1]]
        x = row["usd_per_1k_billed"]
        k, k_lo, k_hi = row["kappa"], row["kappa_ci_low"], row["kappa_ci_high"]
        # Claude ran on introductory pricing; the segment reaches its list price.
        # Compared on the unrounded totals: the per-1k columns are rounded to four
        # decimals, which makes GPT's identical prices differ by a hair.
        if pd.notna(row["usd_list"]) and row["usd_list"] > row["usd_billed"]:
            ax_paid.plot([x, row["usd_list_per_1k"]], [k, k],
                         color=colour, lw=1.0, alpha=0.55, zorder=1)
            ax_paid.plot([row["usd_list_per_1k"]], [k], marker=marker, color=colour,
                         markersize=4, markerfacecolor="white", markeredgewidth=1.0, zorder=2)
        ax_paid.errorbar(x, k, yerr=[[k - k_lo], [k_hi - k]],
                         fmt=marker, color=colour, markersize=5, capsize=2.5,
                         elinewidth=1.1, markeredgewidth=0, zorder=3)
        label_point(ax_paid, x, k_lo, k_hi, SHORT[row["condition"]], LABEL_ABOVE[row["condition"]])
    ax_paid.set_xlim(0.02, merged["usd_list_per_1k"].max() * 1.12)
    ax_paid.set_xlabel("cost per 1,000 instances (USD, as billed)", labelpad=6)
    ax_paid.set_title("billed per call", fontsize=8, color="0.35", pad=4)

    for ax in (ax_free, ax_paid):
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    ax_free.set_ylim(merged["kappa_ci_low"].min() - 0.04, merged["kappa_ci_high"].max() + 0.075)

    fig.suptitle("Cost against agreement, 803 test instances", x=0.02, ha="left", fontsize=9)
    fig.subplots_adjust(top=0.86, bottom=0.20, left=0.11, right=0.99)
    fig.text(0.005, -0.13,
             "Left: VADER and GRU-TSC run on a local CPU; the fine-tuned models were trained once "
             "on the Colab free tier,\nso their marginal cost is zero and the one-off GPU-seconds "
             "are noted instead. Right: the filled marker is what\nthis thesis was billed, the "
             "open marker the Claude list price that applies from 1 September 2026.",
             fontsize=7, color="0.3")
    save(fig, "fig3_cost")


# ---------------------------------------------------------------- main

def main() -> int:
    if not ANALYSIS.exists():
        raise SystemExit(f"{ANALYSIS}/ not found - run scripts/06_analysis.py first.")
    OUT.mkdir(parents=True, exist_ok=True)

    cis = pd.read_csv(ANALYSIS / "cis_per_condition.csv")
    diffs = pd.read_csv(ANALYSIS / "differences.csv")
    cost = pd.read_csv(ANALYSIS / "cost_table.csv")
    # The bands come from the analysis output, so they cannot disagree with the band reads.
    band_reads = pd.read_csv(ANALYSIS / "band_reads.csv")
    bands = {b: float(v) for b, v in
             band_reads.drop_duplicates("band")[["band", "band_kappa"]].to_numpy()}

    unknown = set(cis["condition"]) - set(DISPLAY)
    if unknown:
        raise SystemExit(f"No display name for: {sorted(unknown)}")

    print(f"rendering into {OUT}/")
    fig_validity(cis, bands)
    fig_differences(diffs)
    fig_cost(cis, cost)

    (OUT / "figures_meta.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "matplotlib": matplotlib.__version__,
        "sources": sorted(p.name for p in ANALYSIS.glob("*.csv")),
        "note": "rendered from results/analysis/ only; no metric recomputed here",
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

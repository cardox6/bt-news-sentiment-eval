# Validating LLM Annotation of Target-Dependent Sentiment in Political News Against Expert Inter-Coder Agreement

> **Finding:** Current LLMs label sentiment toward political actors in news about
> as well as a fine-tuned transformer, and about as well as expert coders agree
> with each other across all examples (κ = 0.72). No LLM reaches the experts'
> agreement on consolidated examples (κ = 0.93).

Bachelor's thesis by Matias Cardone, CODE University of Applied Sciences, Berlin.

This repository holds the evaluation pipeline and every prediction behind the
thesis. It scores seven annotation conditions on the same 803 crowd-labelled
instances from the NewsMTSC test split (Hamborg & Donnay, 2021): a lexicon
(VADER), two fine-tuned transformers (DistilBERT, RoBERTa-base), and two LLMs
(GPT-5.6 Terra, Claude Sonnet 5), each zero-shot and 5-shot. It also reproduces
the dataset authors' GRU-TSC model as a published reference.

The aiFeelNews capstone is a separate engineering project; this repository holds
the analytical comparison.

## Results

All conditions run on the 803-instance test split. Intervals are 95%
sentence-cluster bootstrap CIs (B = 10,000, seed 42). Cohen's κ is the primary
metric and macro F1 the secondary one; the table is sorted by κ. It bolds no row
because no difference fixed in advance excludes zero.

| Condition | Family | κ (95% CI) | Macro F1 (95% CI) |
|---|---|---|---|
| RoBERTa-base, fine-tuned | fine-tuned | 0.758 (0.719–0.796) | 0.836 (0.809–0.862) |
| GRU-TSC *(published reference)* | reference | 0.752 (0.712–0.792) | 0.830 (0.802–0.858) |
| GPT-5.6 Terra, 5-shot | LLM | 0.726 (0.684–0.768) | 0.821 (0.794–0.848) |
| GPT-5.6 Terra, 0-shot | LLM | 0.708 (0.666–0.750) | 0.813 (0.784–0.840) |
| Claude Sonnet 5, 0-shot | LLM | 0.687 (0.643–0.730) | 0.790 (0.759–0.820) |
| Claude Sonnet 5, 5-shot | LLM | 0.685 (0.642–0.728) | 0.791 (0.760–0.820) |
| DistilBERT, fine-tuned | fine-tuned | 0.669 (0.623–0.712) | 0.777 (0.746–0.807) |
| VADER, sentence-level | lexicon | 0.277 (0.224–0.330) | 0.513 (0.477–0.549) |

![κ and macro F1 per condition with 95% CIs, against the two published expert values](results/figures/fig1_validity.png)

**Figure 1.** Agreement with the gold labels on the 803-instance test split, by
condition, ordered by κ: (a) Cohen's κ, (b) macro F1. Points are estimates and bars
are 95% sentence-cluster bootstrap intervals (B = 10,000, seed 42, 747 sentences
resampled). In panel (a), dotted and dashed lines mark the published expert
inter-coder values, κ<sub>C</sub> = 0.72 across all examples and κ<sub>C</sub> = 0.93
across consolidated examples (Hamborg and Donnay, 2021). Marker shape distinguishes
method family for black-and-white reading. Four-decimal values in
[`results/analysis/cis_per_condition.csv`](results/analysis/cis_per_condition.csv).

- **No difference fixed in advance excludes zero.** The analysis plan fixed six
  comparisons before computing any interval: fine-tuned vs. published model, LLM
  vs. published model, fine-tuned vs. LLM, 5-shot vs. 0-shot for each LLM, and
  GPT vs. Claude at 0-shot. All twelve intervals (six comparisons, two metrics)
  contain zero, and none reaches beyond ±0.08 in κ or ±0.05 in macro F1. With 803
  instances the comparisons could detect differences of 0.04 to 0.07 in κ and 0.03
  to 0.05 in macro F1 with 80% power.
- **LLMs match expert agreement across all examples, not on consolidated ones.**
  Every LLM condition's κ interval contains the published all-examples expert
  value (0.72) and lies below the consolidated expert value (0.93).
- **The lexicon baseline trails far behind.** VADER reaches κ = 0.277 and
  macro F1 = 0.513.
- **LLM labels cost cents.** Labelling 1,000 instances cost $0.47 (GPT-5.6 Terra,
  0-shot) to $1.74 (Claude Sonnet 5, 5-shot). The fine-tuned models trained in
  about 10 minutes (DistilBERT) and 20 minutes (RoBERTa-base) on a free Colab GPU.
  On that GPU they label one instance in 5 to 9 ms, against about 1 s (GPT) and
  2.3 s (Claude) per API call.
- **The pipeline reproduces the published model.** GRU-TSC reaches macro F1 =
  0.829 on the full 1,146-instance devtest set; the paper reports 0.831.

Full tables: `results/summary.md` lists every run on dev and test;
`results/analysis/` holds the intervals, differences, expert-value reads (`band_reads.csv`), cost table, and
target slices; `results/error_analysis/`, `results/latency/` and
`results/precision/` hold the error analysis, the timing summary and the
detectable differences.

## Reproduce

### Verify every number: minutes, no API keys, no GPU

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.11 if missing.

```bash
git clone https://github.com/cardox6/bt-news-sentiment-eval.git
cd bt-news-sentiment-eval
uv sync
uv run pytest                                # 19 tests
uv run python scripts/01_download_data.py    # fetch NewsMTSC, verify sha256 against the pinned commit
uv run python scripts/11_fewshot_draw.py     # redraw the few-shot exemplars, compare with the pinned file
uv run python scripts/12_billing_check.py    # compare the LLM runs' tokens and prices with the providers' usage exports
uv run python scripts/99_compile_results.py  # recompute all metrics from the committed predictions
uv run python scripts/06_analysis.py         # recompute CIs, differences, expert-value reads, slices (seed 42)
uv run python scripts/07_figures.py          # redraw the three figures from the analysis outputs
uv run python scripts/08_error_analysis.py   # recount the error analysis from the hand coding
uv run python scripts/09_latency.py          # summarise the inference timings of the fine-tuned models
uv run python scripts/10_detectable_difference.py  # smallest difference each comparison could detect
```

Every script from `99_compile_results.py` on rewrites its outputs under
`results/`. Run `git diff` afterwards: every CSV matches the committed version, and
only the timestamp and commit hash change in `results/analysis/analysis_meta.json`
and `results/figures/figures_meta.json`. The figure files can differ in their bytes
across platforms, although they show the same data.

`scripts/reproduce.py` runs these steps in one command and compares the outputs with
the committed copies, the PNG figures pixel by pixel; CI runs it on every push.
[`evidence/billing/README.md`](evidence/billing/README.md) explains the billing check.

### Regenerate the predictions

Each condition writes a new run folder under `results/runs/`.

```bash
# VADER, local CPU
uv run python scripts/03_run_vader.py

# GRU-TSC, throwaway environment (NewsSentiment pins old torch and transformers)
uv run --no-project --python 3.11 --with "NewsSentiment==1.2.28" --with "numpy<2" \
  python scripts/04_reproduce_grutsc.py

# LLMs: copy .env.example to .env and add OPENAI_API_KEY and ANTHROPIC_API_KEY,
# then run once per provider (openai, anthropic) and shot count (0, 5)
uv run python scripts/05_run_llm.py --provider openai --shots 0 --split test --frozen
```

For DistilBERT and RoBERTa-base, open `notebooks/finetune_newsmtsc.ipynb` in
Colab on a free T4 GPU and run all cells. The notebook exports run folders as a
zip; unzip them into `results/runs/`.

The four LLM test runs cost $3.19 in total at August 2026 prices.
`scripts/05_run_llm.py` and `prompts/README.md` document the development
workflow: dev-split rounds, the adoption rule for template v2, the prompt freeze,
and the repeat-pass stability check.

## Design

- **Predictions first.** Every condition, whether a local script, a Colab
  notebook, or an API run, writes the same `predictions.csv` and `meta.json` into
  `results/runs/<id>/`. One local code path recomputes every metric, so no number
  depends on the environment that produced it. Git tracks the run folders, so each
  thesis number traces to a commit and a run folder.
- **Torch-free main environment.** The Colab notebook fine-tunes with the default
  hyperparameters of the
  [Bucher & Martini toolkit](https://github.com/mnbucher/text-cls-llms). GRU-TSC
  runs in its own environment because NewsSentiment pins `transformers<=4.24`,
  `torch<2.1`, and `python<3.12`.
- **Decisions recorded where they execute.** The `scripts/06_analysis.py`
  docstring holds the statistical plan, fixed on 2026-08-04 before any interval was
  computed. `src/bt_eval/llm.py` and `prompts/README.md` hold the LLM protocol and
  its dated amendments. Each run's `meta.json` records its provenance.

## Data

All data comes from
[Hamborg's NewsMTSC repository](https://github.com/fhamborg/NewsMTSC), pinned to
commit `6b838e0`, the commit the Hugging Face mirror also pins. The thesis uses
the dataset author's dev/test split of the published `rw` devtest set:

| File | Instances | Role |
|---|---:|---|
| `rw/train.jsonl` | 8,739 | few-shot exemplars, fine-tuning |
| `rw/dev.jsonl` | 343 | prompt development, fine-tuning validation |
| `rw/test.jsonl` | 803 | the test set every condition is scored on |
| `rw/devtest.jsonl` | 1,146 | dev + test as published; the set behind the 0.831 reference |

Dev and test partition devtest exactly. `scripts/01_download_data.py` verifies all
four files by sha256 against the pinned commit. The paper's "F1m" means macro F1
and reports it on a 0–100 scale (83.1).

## Layout

- `src/bt_eval/`: loaders, metrics, run-folder contract, condition implementations
- `scripts/`: numbered in order of use; `06` runs the statistical analysis, `07`
  draws the figures, `08` recounts the error analysis, `09` summarises the latency
  runs, `10` computes the detectable differences, `11` redraws the few-shot
  exemplars, `12` checks the LLM costs against the billing evidence, `99` compiles
  the metrics; `reproduce.py` runs every check in one command
- `prompts/`: versioned templates (v1 frozen, v2 kept as development evidence) and
  pinned exemplars
- `configs/base.yaml`: seeds, paths, thresholds, pinned model IDs, published
  reference points
- `results/runs/`: committed run outputs; `results/analysis/`: committed
  statistical outputs; `results/figures/`: thesis figures;
  `results/error_analysis/`: the hand-coded error types and the counts derived from them;
  `results/latency/`: per-instance inference timings of the fine-tuned models;
  `results/precision/`: the smallest difference each comparison could detect
- `evidence/billing/`: the providers' token and cost exports, trimmed to the days
  with usage
- `notebooks/`: the Colab notebooks for fine-tuning and for timing inference;
  `data/`: dataset files (gitignored)
- `tests/`: schema, metric, and prompt-protocol tests

## License and citation

The code is released under the [MIT License](LICENSE).

The NewsMTSC dataset is MIT-licensed. Cite it when you use the data:

> Felix Hamborg and Karsten Donnay. 2021. NewsMTSC: A Dataset for
> (Multi-)Target-dependent Sentiment Classification in Political News Articles.
> In *Proceedings of EACL 2021*, pages 1663–1675.
> [aclanthology.org/2021.eacl-main.142](https://aclanthology.org/2021.eacl-main.142)


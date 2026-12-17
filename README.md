# bt-news-sentiment-eval

Bachelor thesis evaluation pipeline comparing classical (VADER), fine-tuned
transformer (DistilBERT, RoBERTa-base), and LLM (GPT / Claude, zero- and
few-shot) approaches to target-dependent sentiment annotation in political
news, against the NewsMTSC gold standard (Hamborg & Donnay, 2021) and its
published reference points (GRU-TSC F1m = 83.1 on the full devtest set; expert
inter-coder band κC = 0.72 / 0.93).

Thesis: Matias Cardone, CODE University of Applied Sciences, Berlin.
Related but distinct from the aiFeelNews capstone: the capstone is an
engineering deliverable, this repo is the analytical comparison.

## Results

All seven conditions plus the published reference on the 803-instance test
split. Intervals are 95% sentence-cluster bootstrap CIs (B = 10,000, seed 42);
no row is highlighted because the modern conditions are statistically
indistinguishable (see below).

| Condition | Family | Macro F1 | 95% CI | κ | 95% CI |
|---|---|---:|---|---:|---|
| RoBERTa-base, fine-tuned | fine-tuned | 0.837 | 0.809–0.862 | 0.758 | 0.719–0.797 |
| GRU-TSC *(published reference)* | reference | 0.830 | 0.802–0.858 | 0.752 | 0.712–0.792 |
| GPT-5.6 Terra, 5-shot | LLM | 0.821 | 0.794–0.848 | 0.726 | 0.684–0.768 |
| GPT-5.6 Terra, 0-shot | LLM | 0.813 | 0.784–0.840 | 0.708 | 0.666–0.750 |
| Claude Sonnet 5, 5-shot | LLM | 0.791 | 0.760–0.820 | 0.685 | 0.642–0.728 |
| Claude Sonnet 5, 0-shot | LLM | 0.790 | 0.759–0.820 | 0.687 | 0.643–0.730 |
| DistilBERT, fine-tuned | fine-tuned | 0.777 | 0.746–0.807 | 0.669 | 0.623–0.712 |
| VADER, sentence-level | lexicon | 0.513 | 0.477–0.549 | 0.277 | 0.224–0.330 |

Expert inter-coder bands (published): κC = 0.72 on all examples · 0.93 on
consolidated examples. Machine-readable names and full precision:
`results/analysis/cis_per_condition.csv`.

The six pre-registered pairwise differences all contain zero: the modern
conditions are statistically indistinguishable at this test size. Every LLM
condition's κ interval contains the published expert all-examples band (0.72);
no condition approaches the consolidated band (0.93). The GRU-TSC reproduction
lands at macro F1 = 82.9 on the full devtest set against the published 83.1.
Full tables: `results/summary.md` and `results/analysis/`.

## Design

**Predictions-first.** Every condition — local script, Colab notebook, or API
run — writes the same `predictions.csv` + `meta.json` into `results/runs/<id>/`.
Metrics are recomputed locally and uniformly, so no condition's numbers depend
on the environment that produced them. Run folders are committed: they are the
evidence base each thesis number traces to (git commit + run folder).

The local environment is torch-free on purpose: fine-tuning happens in a
Colab notebook wrapping the default hyperparameters of the
[Bucher & Martini toolkit](https://github.com/mnbucher/text-cls-llms);
GRU-TSC runs in an isolated throwaway env because NewsSentiment pins
`transformers<=4.24`, `torch<2.1`, `python<3.12`.

Methodological decisions are recorded where they execute: the LLM protocol and
its dated amendments in `src/bt_eval/llm.py` and `prompts/README.md`, per-run
provenance in each `results/runs/<id>/meta.json`, and the pre-registered
statistical plan in the `scripts/06_analysis.py` docstring.

## Data

Everything comes from [Hamborg's repository](https://github.com/fhamborg/NewsMTSC),
pinned to the commit the Hugging Face mirror also pins (`6b838e0`). The thesis
evaluates on the author's own dev/test split of the published test-rw set:

| file | instances | role |
|---|---|---|
| `rw/train.jsonl` | 8,739 | few-shot exemplars, fine-tuning |
| `rw/dev.jsonl` | 343 | prompt development, fine-tuning validation |
| `rw/test.jsonl` | 803 | the test set every condition is scored on |
| `rw/devtest.jsonl` | 1,146 | dev + test as published; the set behind the 83.1 reference |

dev and test partition devtest exactly; the download script checksum-verifies
all four files against the pinned commit. F1m in the paper means macro F1.

## Reproducing the numbers

Every number and figure in the thesis can be verified from the committed
evidence alone — no API keys, no GPU, about a minute:

```
uv sync --locked                     # install the exact versions in uv.lock
uv run python scripts/reproduce.py   # recompute everything, compare with the committed results
```

`reproduce.py` runs `01_download_data.py` (sha256-verify the dataset),
`02_eda.py`, `99_compile_results.py` (metrics from the committed predictions),
`06_analysis.py` (CIs, band reads, slices; seed 42) and `07_figures.py`, then
compares each output with its committed copy. It exits 0 when every file
matches and leaves the working tree as it found it; otherwise it names the files
that differ. `uv run pytest` runs the 19 tests. GitHub Actions runs both on
every push to `main` and on every pull request.

Regenerating the predictions themselves is the deeper tier: `03_run_vader.py`
locally; `04_reproduce_grutsc.py` in its isolated env
(`uv run --no-project --python 3.11 --with "NewsSentiment==1.2.28" --with "numpy<2" python scripts/04_reproduce_grutsc.py`);
`notebooks/finetune_newsmtsc.ipynb` on a free Colab T4 for the fine-tuned
conditions; and `05_run_llm.py` for the four LLM conditions (API keys in `.env`,
copied from `.env.example`; roughly $3 at the recorded prices). The development
workflow — dev-split evaluation, the prompt freeze, the repeat-pass stability
check — is documented in `scripts/05_run_llm.py` and `prompts/README.md`.

## Layout

- `src/bt_eval/` — loaders, metrics, run-folder contract, condition implementations
- `scripts/` — numbered in order of use; `99` compiles, `06` is the statistical analysis, `reproduce.py` reruns the evidence tier
- `prompts/` — versioned templates (v1 frozen, v2 kept as development evidence) + pinned exemplars
- `configs/base.yaml` — seeds, paths, thresholds, pinned model IDs, published reference points
- `results/runs/` — committed run outputs; `results/analysis/` — committed statistical outputs
- `data/` — gitignored dataset payloads; `notebooks/` — the Colab fine-tuning notebook
- `tests/` — schema, metric, and prompt-protocol tests

License: code will be released publicly at thesis submission (dataset is MIT,
Hamborg & Donnay 2021 — cite it when using the data).

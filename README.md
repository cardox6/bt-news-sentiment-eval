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

## Design

**Predictions-first.** Every condition — local script, Colab notebook, or API
run — writes the same `predictions.csv` + `meta.json` into `results/runs/<id>/`.
Metrics are recomputed locally and uniformly by `scripts/99_compile_results.py`,
so no condition's numbers depend on the environment that produced them. Run
folders are committed: they are the evidence base each thesis number traces to
(git commit + run folder).

The local environment is torch-free on purpose: fine-tuning happens in a
Colab notebook wrapping the [Bucher & Martini toolkit](https://github.com/mnbucher/text-cls-llms)
at default hyperparameters; GRU-TSC runs in an isolated throwaway env because
NewsSentiment pins `transformers<=4.24`, `torch<2.1`, `python<3.12`.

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

## Quickstart

```
uv sync
uv run pytest
uv run python scripts/01_download_data.py   # fetch or checksum-verify the four files
uv run python scripts/02_eda.py             # expect test: 803 instances / 747 sentences
uv run python scripts/03_run_vader.py       # condition 1, the lexicon floor
uv run --no-project --python 3.11 --with NewsSentiment --with "numpy<2" python scripts/04_reproduce_grutsc.py
uv run python scripts/99_compile_results.py
```

API keys (Phase 2): copy `.env.example` to `.env` and fill in. Never committed.

## Layout

- `src/bt_eval/` — loaders, metrics, run-folder contract, condition implementations
- `scripts/` — numbered in order of use
- `prompts/` — frozen prompt templates + pinned few-shot exemplars (protocol in its README)
- `configs/base.yaml` — seeds, paths, thresholds, model IDs, published reference points
- `results/runs/` — committed run outputs; `data/` — gitignored dataset payloads
- `notebooks/` — exploration + the Colab fine-tuning notebook; never canonical

License: code will be released publicly at thesis submission (dataset is MIT,
Hamborg & Donnay 2021 — cite it when using the data).

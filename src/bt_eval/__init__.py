"""Evaluation pipeline for the bachelor thesis.

Compares classical (VADER), fine-tuned transformer (DistilBERT, RoBERTa-base),
and LLM (zero-/few-shot) sentiment annotation against the NewsMTSC gold standard
(Hamborg & Donnay, 2021) on English political news.

Architecture: predictions-first. Every condition, wherever it runs, writes the
same predictions.csv + meta.json into results/runs/<id>/; metrics are computed
locally and uniformly by scripts/99_compile_results.py.
"""

__version__ = "0.1.0"

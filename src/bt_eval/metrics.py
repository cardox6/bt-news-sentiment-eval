"""Uniform metrics for all seven conditions.

Primary: Cohen's kappa against the gold labels.
Secondary: F1m, which Hamborg & Donnay (2021) define as macro F1 over all three
classes ("macro F1 on all (F1m) and only the positive and negative classes
(F1pn)"). F1pn is reported alongside, as in the paper; weighted F1 stays in
the output as a diagnostic, not a headline, next to per-class P/R/F1. The
published reference F1m = 83.1 (GRU-TSC) was computed on the full devtest set,
not the 803-instance test split.

Changed 2026-12-28: this docstring listed F1m as primary and kappa as secondary
until then. Every run reports both, and no computed value changed.
"""

from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
)


def f1_macro(y_true: list[int], y_pred: list[int]) -> float:
    """F1m in the paper's terms."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def f1_pos_neg(y_true: list[int], y_pred: list[int]) -> float:
    """F1pn in the paper's terms: macro F1 over the positive and negative classes only."""
    return float(f1_score(y_true, y_pred, labels=[-1, 1], average="macro", zero_division=0))


def f1_weighted(y_true: list[int], y_pred: list[int]) -> float:
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def cohen_kappa(y_true: list[int], y_pred: list[int]) -> float:
    return float(cohen_kappa_score(y_true, y_pred))


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    return float(accuracy_score(y_true, y_pred))


def per_class_report(y_true: list[int], y_pred: list[int]) -> dict:
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)


def summarize(y_true: list[int], y_pred: list[int]) -> dict:
    """Everything the Results chapter needs from one condition, in one dict."""
    return {
        "n": len(y_true),
        "accuracy": accuracy(y_true, y_pred),
        "f1_macro": f1_macro(y_true, y_pred),
        "f1_pos_neg": f1_pos_neg(y_true, y_pred),
        "f1_weighted": f1_weighted(y_true, y_pred),
        "cohen_kappa_vs_gold": cohen_kappa(y_true, y_pred),
        "per_class": per_class_report(y_true, y_pred),
    }

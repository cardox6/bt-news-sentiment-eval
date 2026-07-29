"""Condition 1: the lexicon floor (VADER, sentence-level, unmodified).

Applied exactly as designed: one polarity per sentence, the published +-0.05
cuts on the compound score, used as the prediction for every target in the
sentence. No target windowing on purpose; where this fails (multi-target
sentences with mixed polarity) is exactly what target-dependent methods
exist to handle.
"""

from __future__ import annotations

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .data import Example

_VADER = SentimentIntensityAnalyzer()


def vader_predict(
    ex: Example, pos_threshold: float = 0.05, neg_threshold: float = -0.05
) -> int:
    score = _VADER.polarity_scores(ex.sentence)["compound"]
    if score >= pos_threshold:
        return 1
    if score <= neg_threshold:
        return -1
    return 0

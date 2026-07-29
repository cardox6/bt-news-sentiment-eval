import pytest

from bt_eval.metrics import summarize


def test_perfect_predictions() -> None:
    y = [-1, 0, 1, 0, 1]
    m = summarize(y, y)
    assert m["n"] == 5
    assert m["accuracy"] == 1.0
    assert m["f1_macro"] == 1.0
    assert m["f1_pos_neg"] == 1.0
    assert m["f1_weighted"] == 1.0
    assert m["cohen_kappa_vs_gold"] == 1.0


def test_majority_class_prediction_is_penalized() -> None:
    # Neutral-heavy truth (like test-rw) and an all-neutral predictor:
    # kappa must be 0, and macro must punish harder than weighted.
    y_true = [0, 0, 0, 0, 1, -1]
    y_pred = [0, 0, 0, 0, 0, 0]
    m = summarize(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["cohen_kappa_vs_gold"] == 0.0
    assert m["f1_macro"] < m["f1_weighted"]
    # F1pn ignores neutral entirely, so the all-neutral predictor scores zero.
    assert m["f1_pos_neg"] == 0.0


def test_f1_pos_neg_rewards_polar_classes_only() -> None:
    # Perfect on positive/negative, wrong on both neutrals: F1pn stays high
    # because precision on the polar classes is what it measures.
    y_true = [1, -1, 0, 0]
    y_pred = [1, -1, 1, -1]
    m = summarize(y_true, y_pred)
    assert m["f1_pos_neg"] == pytest.approx(2 / 3)
    assert m["f1_pos_neg"] > m["f1_macro"]


def test_summarize_has_all_result_chapter_keys() -> None:
    m = summarize([0, 1], [0, 1])
    for key in (
        "n",
        "accuracy",
        "f1_macro",
        "f1_pos_neg",
        "f1_weighted",
        "cohen_kappa_vs_gold",
        "per_class",
    ):
        assert key in m

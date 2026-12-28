import numpy as np
import pytest
from sklearn.metrics import f1_score

from triage.metrics import accuracy, calibration_error, choose_cutoff, fit_temperature, macro_f1, softmax, triage


def test_scores_match_scikit_learn():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 7, 500), rng.integers(0, 7, 500)
    assert macro_f1(y, pred, 7) == pytest.approx(f1_score(y, pred, average="macro"))
    assert accuracy(y, pred) == pytest.approx((y == pred).mean())


def two_class(confidences, correct):
    """Predictions of class 0 with the given confidence, right or wrong as asked."""
    c = np.array(confidences)
    return np.where(correct, 0, 1), np.stack([c, 1 - c], axis=1)


def test_cutoff_is_the_lowest_that_meets_the_target():
    y, probs = two_class([0.99, 0.95, 0.9, 0.8, 0.7], [True, True, True, False, False])
    assert choose_cutoff(y, probs, 0.75) == pytest.approx(0.8)
    assert choose_cutoff(y, probs, 1.0) == pytest.approx(0.9)


def test_cutoff_never_splits_messages_with_equal_confidence():
    y, probs = two_class([0.9, 0.8, 0.8], [True, True, False])
    assert choose_cutoff(y, probs, 1.0) == pytest.approx(0.9)


def test_unreachable_target_is_an_error():
    y, probs = two_class([0.9, 0.8], [False, False])
    with pytest.raises(ValueError):
        choose_cutoff(y, probs, 0.95)


def test_triage_counts_both_queues():
    y, probs = two_class([0.9, 0.8, 0.6, 0.55], [True, False, True, True])
    out = triage(y, probs, 0.8)
    assert out["human_share"] == 0.5 and out["auto_count"] == 2 and out["auto_accuracy"] == 0.5
    assert triage(y, probs, 0.99)["auto_accuracy"] is None


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4000, 5))
    y = np.array([rng.choice(5, p=p) for p in softmax(logits)])
    t = fit_temperature(logits * 3, y)
    assert t == pytest.approx(3, rel=0.1)
    assert calibration_error(y, softmax(logits * 3, t)) < calibration_error(y, softmax(logits * 3))

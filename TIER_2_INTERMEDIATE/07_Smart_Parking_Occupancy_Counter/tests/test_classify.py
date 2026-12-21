"""Tests for the threshold classifier."""

import numpy as np
import pytest

from parking_occupancy.classify import ThresholdClassifier


def test_decide_respects_polarity():
    greater = ThresholdClassifier(threshold=0.5, polarity=">")
    less = ThresholdClassifier(threshold=0.5, polarity="<")
    assert greater.decide(0.9) is True
    assert greater.decide(0.1) is False
    assert less.decide(0.1) is True
    assert less.decide(0.9) is False


def test_margin_is_positive_on_the_occupied_side():
    greater = ThresholdClassifier(threshold=1.0, polarity=">", scale=2.0)
    assert greater.margin(3.0) == pytest.approx(1.0)
    assert greater.margin(-1.0) == pytest.approx(-1.0)
    less = ThresholdClassifier(threshold=1.0, polarity="<", scale=2.0)
    assert less.margin(0.0) == pytest.approx(0.5)
    assert less.margin(2.0) == pytest.approx(-0.5)


def test_calibration_finds_a_separating_threshold():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(0.2, 0.05, 200), rng.normal(0.8, 0.05, 200)])
    labels = np.array([0] * 200 + [1] * 200)
    classifier = ThresholdClassifier.calibrate(scores, labels)
    assert classifier.polarity == ">"
    assert 0.3 < classifier.threshold < 0.7
    predicted = np.array([classifier.decide(score) for score in scores])
    assert predicted.mean() == pytest.approx(labels.mean(), abs=0.02)
    assert classifier.scale > 0


def test_calibration_can_flip_polarity():
    scores = np.concatenate([np.linspace(0.6, 0.9, 100), np.linspace(0.0, 0.3, 100)])
    labels = np.array([0] * 100 + [1] * 100)
    classifier = ThresholdClassifier.calibrate(scores, labels)
    assert classifier.polarity == "<"


def test_calibration_rejects_a_single_class_sample():
    with pytest.raises(ValueError, match="both 0 and 1"):
        ThresholdClassifier.calibrate([0.1, 0.2, 0.3], [1, 1, 1])


def test_calibration_rejects_constant_scores():
    with pytest.raises(ValueError, match="identical"):
        ThresholdClassifier.calibrate([0.5] * 10, [0, 1] * 5)


def test_invalid_polarity_is_rejected():
    with pytest.raises(ValueError, match="polarity"):
        ThresholdClassifier(threshold=0.5, polarity="=")


def test_non_positive_scale_is_rejected():
    with pytest.raises(ValueError, match="scale"):
        ThresholdClassifier(threshold=0.5, scale=0.0)

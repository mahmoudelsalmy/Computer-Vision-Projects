"""Metric tests against hand-computed values.

The reference case is small enough to verify on paper:

    y_true  = [1, 1, 1, 0, 0, 0]
    y_score = [0.9, 0.6, 0.4, 0.35, 0.7, 0.1]
    threshold 0.5 -> y_pred = [1, 1, 0, 0, 1, 0]
    tp = 2, fn = 1, fp = 1, tn = 2
    sensitivity = 2/3, specificity = 2/3, precision = 2/3, accuracy = 4/6
    ROC AUC = 7/9 (seven of nine positive/negative pairs ordered correctly)
"""

import math

import pytest

from metrics import (
    binary_metrics,
    confusion_counts,
    expected_calibration_error,
    reliability_bins,
    roc_auc,
)

Y_TRUE = [1, 1, 1, 0, 0, 0]
Y_SCORE = [0.9, 0.6, 0.4, 0.35, 0.7, 0.1]


def test_confusion_counts():
    counts = confusion_counts(Y_TRUE, [1, 1, 0, 0, 1, 0])
    assert counts == {"tp": 2, "fp": 1, "tn": 2, "fn": 1}


def test_accuracy_sensitivity_specificity_precision_f1():
    metrics = binary_metrics(Y_TRUE, Y_SCORE, threshold=0.5)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["sensitivity"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == pytest.approx(2 / 3)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["prevalence"] == pytest.approx(0.5)


def test_sensitivity_and_specificity_move_in_opposite_directions():
    high = binary_metrics(Y_TRUE, Y_SCORE, threshold=0.8)
    low = binary_metrics(Y_TRUE, Y_SCORE, threshold=0.2)
    assert high["specificity"] > low["specificity"]
    assert high["sensitivity"] < low["sensitivity"]


def test_roc_auc_matches_the_hand_computed_pair_count():
    assert roc_auc(Y_TRUE, Y_SCORE) == pytest.approx(7 / 9)


def test_perfect_and_inverted_scores():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)


def test_single_class_input_returns_none_instead_of_inventing_values():
    metrics = binary_metrics([1, 1, 1], [0.6, 0.7, 0.9], threshold=0.5)
    assert metrics["roc_auc"] is None
    assert metrics["specificity"] is None
    # Every image is positive, so precision is trivially 1.0 and carries no information.
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["sensitivity"] == pytest.approx(1.0)

    negatives_only = binary_metrics([0, 0, 0], [0.1, 0.2, 0.9], threshold=0.5)
    assert negatives_only["sensitivity"] is None
    assert negatives_only["specificity"] == pytest.approx(2 / 3)
    assert negatives_only["roc_auc"] is None


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        binary_metrics([], [], threshold=0.5)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        binary_metrics([0, 1], [0.5], threshold=0.5)


def test_reliability_bins_account_for_every_image():
    bins = reliability_bins(Y_TRUE, Y_SCORE, n_bins=10)
    assert sum(entry["count"] for entry in bins) == len(Y_TRUE)
    assert len(bins) == 10


def test_ece_is_zero_for_a_perfectly_calibrated_bin():
    # Four images with confidence 0.5, of which half are positive.
    assert expected_calibration_error([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5], n_bins=10) == pytest.approx(0.0)


def test_ece_is_the_confidence_gap_for_overconfident_predictions():
    # All predictions at 0.9 confidence, all correct: gap = 1.0 - 0.9 = 0.1
    assert expected_calibration_error([1, 1, 1, 1], [0.9, 0.9, 0.9, 0.9], n_bins=10) == pytest.approx(0.1, abs=1e-9)


def test_ece_matches_a_hand_computed_two_bin_case():
    y_true = [1, 1, 0, 0]
    y_prob = [0.9, 0.9, 0.1, 0.1]
    # bin 8: confidence 0.9, observed 1.0 -> gap 0.1 (weight 0.5)
    # bin 0: confidence 0.1, observed 0.0 -> gap 0.1 (weight 0.5)
    assert expected_calibration_error(y_true, y_prob, n_bins=10) == pytest.approx(0.1)


def test_metrics_are_serialisable_floats():
    import json

    payload = json.dumps(binary_metrics(Y_TRUE, Y_SCORE, threshold=0.5))
    assert "sensitivity" in payload


def test_single_class_auc_is_none_not_nan():
    value = roc_auc([1, 1], [0.2, 0.8])
    assert value is None
    assert not (isinstance(value, float) and math.isnan(value))

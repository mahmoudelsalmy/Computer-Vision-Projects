"""Threshold-selection tests.

Selection happens on validation data only, so the tests check the rule itself:
Youden's J is maximised, ties resolve reproducibly, and a sensitivity target
returns the highest threshold that still meets it.
"""

import pytest

from metrics import binary_metrics, select_threshold, threshold_for_sensitivity


def test_youden_picks_a_perfectly_separating_threshold():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.8, 0.9]
    chosen = select_threshold(y_true, y_score)
    assert 0.2 < chosen["threshold"] <= 0.8
    assert chosen["sensitivity"] == pytest.approx(1.0)
    assert chosen["specificity"] == pytest.approx(1.0)
    assert chosen["youden_j"] == pytest.approx(1.0)


def test_youden_finds_the_interior_optimum_when_no_threshold_is_perfect():
    # One negative outranks every positive, so no threshold separates the classes.
    y_true = [0, 0, 0, 1, 1, 1]
    y_score = [0.1, 0.2, 0.9, 0.3, 0.4, 0.5]
    chosen = select_threshold(y_true, y_score)
    metrics = binary_metrics(y_true, y_score, chosen["threshold"])
    assert metrics["sensitivity"] + metrics["specificity"] - 1 == pytest.approx(chosen["youden_j"])
    assert chosen["threshold"] == pytest.approx(0.3)
    assert chosen["youden_j"] == pytest.approx(2 / 3)


def test_threshold_selection_is_deterministic():
    y_true = [0, 1, 0, 1, 1, 0, 1, 0]
    y_score = [0.1, 0.9, 0.4, 0.6, 0.55, 0.45, 0.95, 0.05]
    assert select_threshold(y_true, y_score) == select_threshold(y_true, y_score)


def test_threshold_selection_needs_both_classes():
    with pytest.raises(ValueError):
        select_threshold([1, 1, 1], [0.2, 0.5, 0.9])


def test_sensitivity_target_returns_the_highest_qualifying_threshold():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_score = [0.95, 0.8, 0.65, 0.6, 0.55, 0.3, 0.2, 0.1]
    threshold = threshold_for_sensitivity(y_true, y_score, target=0.75)
    assert threshold == pytest.approx(0.65)
    assert binary_metrics(y_true, y_score, threshold)["sensitivity"] == pytest.approx(0.75)


def test_full_sensitivity_falls_back_to_the_lowest_observed_score():
    # The only positive scores lower than every negative, so sensitivity 1.0 is
    # reachable only at the minimum score.
    y_true = [1, 0, 0, 0]
    y_score = [0.1, 0.9, 0.8, 0.7]
    assert threshold_for_sensitivity(y_true, y_score, target=1.0) == pytest.approx(0.1)


def test_sensitivity_target_returns_none_without_positives():
    assert threshold_for_sensitivity([0, 0, 0], [0.1, 0.5, 0.9], target=0.9) is None


def test_chosen_threshold_changes_test_predictions_as_expected():
    y_true = [0, 1]
    y_score = [0.4, 0.45]
    assert binary_metrics(y_true, y_score, 0.5)["tp"] == 0
    assert binary_metrics(y_true, y_score, 0.3)["tp"] == 1

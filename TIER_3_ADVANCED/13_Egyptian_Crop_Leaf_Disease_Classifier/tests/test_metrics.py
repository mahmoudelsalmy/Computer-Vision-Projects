"""Metrics computed from a confusion matrix, checked against hand-worked values."""

from __future__ import annotations

import numpy as np
import pytest

from src import metrics


def test_confusion_matrix_counts_pairs():
    matrix = metrics.confusion_matrix([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], 2)
    assert matrix.tolist() == [[1, 1], [1, 2]]


def test_confusion_matrix_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        metrics.confusion_matrix([0, 1], [0], 2)


def test_confusion_matrix_rejects_out_of_range_labels():
    with pytest.raises(ValueError):
        metrics.confusion_matrix([0, 3], [0, 1], 2)


def test_perfect_predictions_score_one():
    scores = metrics.summarise([0, 1, 2, 2], [0, 1, 2, 2], ["a", "b", "c"])
    assert scores["accuracy"] == pytest.approx(1.0)
    assert scores["macro_f1"] == pytest.approx(1.0)
    assert [row["f1"] for row in scores["per_class"]] == pytest.approx([1.0, 1.0, 1.0])


def test_hand_worked_two_class_case():
    # truth: a a a b b  predictions: a a b b b
    # class a: tp=2 fp=0 fn=1 -> precision 1.0, recall 2/3, f1 = 2*(1*2/3)/(1+2/3) = 0.8
    # class b: tp=2 fp=1 fn=0 -> precision 2/3, recall 1.0, f1 = 0.8
    scores = metrics.summarise([0, 0, 0, 1, 1], [0, 0, 1, 1, 1], ["a", "b"])
    assert scores["accuracy"] == pytest.approx(4 / 5)
    assert scores["macro_f1"] == pytest.approx(0.8)
    assert scores["per_class"][0]["precision"] == pytest.approx(1.0)
    assert scores["per_class"][0]["recall"] == pytest.approx(2 / 3)
    assert scores["per_class"][1]["precision"] == pytest.approx(2 / 3)
    assert scores["per_class"][1]["support"] == 2


def test_always_predicting_one_class_has_zero_recall_elsewhere():
    scores = metrics.summarise([0, 1, 1, 1], [0, 0, 0, 0], ["a", "b"])
    assert scores["accuracy"] == pytest.approx(0.25)
    assert scores["per_class"][1]["recall"] == pytest.approx(0.0)
    assert scores["per_class"][1]["f1"] == pytest.approx(0.0)


def test_accuracy_on_an_empty_matrix_is_an_error():
    with pytest.raises(ValueError):
        metrics.accuracy_from_confusion(np.zeros((3, 3), dtype=np.int64))


def test_top_confusions_returns_off_diagonal_cells():
    matrix = np.array([[5, 3], [1, 6]])
    rows = metrics.top_confusions(matrix, ["a", "b"], k=5)
    assert rows[0] == {"true": "a", "predicted": "b", "count": 3}
    assert len(rows) == 2

"""Tests for the linear score model and the detector file."""

import numpy as np
import pytest

from parking_occupancy.classify import ThresholdClassifier
from parking_occupancy.features import FEATURE_NAMES
from parking_occupancy.scoring import LinearScoreModel, load_detector, save_detector


class Row:
    def __init__(self, values):
        for name, value in zip(FEATURE_NAMES, values):
            setattr(self, name, float(value))

    def as_vector(self, names=FEATURE_NAMES):
        return [float(getattr(self, name)) for name in names]


def synthetic_rows(count=200, seed=0):
    rng = np.random.default_rng(seed)
    empty = rng.normal([0.18, 90.0, 30.0, 200.0], [0.02, 8.0, 4.0, 12.0], size=(count, 4))
    occupied = rng.normal([0.08, 45.0, 18.0, 150.0], [0.02, 8.0, 4.0, 12.0], size=(count, 4))
    rows = np.vstack([empty, occupied])
    labels = [0] * count + [1] * count
    return rows, labels


def test_fitted_model_separates_the_two_classes():
    rows, labels = synthetic_rows()
    model = LinearScoreModel.fit(rows, labels)
    scores = [model.score(Row(row)) for row in rows]
    occupied_scores = [score for score, label in zip(scores, labels) if label == 1]
    empty_scores = [score for score, label in zip(scores, labels) if label == 0]
    assert min(occupied_scores) > max(empty_scores)


def test_model_round_trip_through_a_detector_file(tmp_path):
    rows, labels = synthetic_rows()
    model = LinearScoreModel.fit(rows, labels)
    classifier = ThresholdClassifier.calibrate([model.score(Row(row)) for row in rows], labels)
    path = save_detector(tmp_path / "model.json", model, classifier, {"calibration_sequence": "unit-test"})
    loaded_model, loaded_classifier, provenance = load_detector(path)
    assert loaded_model.weights == pytest.approx(model.weights)
    assert loaded_classifier.threshold == pytest.approx(classifier.threshold)
    assert provenance["calibration_sequence"] == "unit-test"


def test_fit_rejects_a_single_class_sample():
    rows, _ = synthetic_rows(count=20)
    with pytest.raises(ValueError, match="both 0 and 1"):
        LinearScoreModel.fit(rows, [1] * len(rows))


def test_fit_rejects_a_tiny_sample():
    rows, labels = synthetic_rows(count=2)
    with pytest.raises(ValueError, match="at least 10"):
        LinearScoreModel.fit(rows, labels)


def test_model_rejects_mismatched_weights():
    with pytest.raises(ValueError, match="weights"):
        LinearScoreModel(weights=(1.0, 2.0), bias=0.0,
                         mean=(0.0, 0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0, 1.0))


def test_missing_detector_file_is_reported(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_detector(tmp_path / "absent.json")

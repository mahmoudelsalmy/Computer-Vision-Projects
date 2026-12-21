"""Model persistence: the saved archive holds plain arrays and loads without pickle."""

from __future__ import annotations

import numpy as np
import pytest

from vehicle_counter.classifier import (
    CLASSES,
    FEATURE_VERSION,
    N_FEATURES,
    VehicleClassifier,
)


def make_classifier() -> VehicleClassifier:
    rng = np.random.default_rng(7)
    return VehicleClassifier(
        weights=rng.normal(size=(N_FEATURES, len(CLASSES))),
        bias=np.zeros(len(CLASSES)),
        mean=rng.normal(size=N_FEATURES),
        scale=np.ones(N_FEATURES),
    )


def test_round_trip_preserves_predictions(tmp_path):
    classifier = make_classifier()
    path = tmp_path / "model.npz"
    classifier.save(str(path))

    loaded = VehicleClassifier.load(str(path))

    assert loaded.classes == CLASSES
    assert loaded.feature_version == FEATURE_VERSION
    features = np.random.default_rng(3).normal(size=(4, N_FEATURES))
    np.testing.assert_allclose(
        loaded.predict_proba_features(features),
        classifier.predict_proba_features(features),
    )


def test_archive_loads_without_pickle(tmp_path):
    path = tmp_path / "model.npz"
    make_classifier().save(str(path))

    with np.load(path, allow_pickle=False) as data:
        for key in ("weights", "bias", "mean", "scale", "classes", "feature_version"):
            assert data[key].dtype != object
        assert [str(name) for name in data["classes"]] == list(CLASSES)


def test_object_dtype_archive_is_refused(tmp_path):
    """A pickle-bearing archive from an older save is not loaded."""
    path = tmp_path / "legacy.npz"
    classifier = make_classifier()
    np.savez(
        path,
        weights=classifier.weights,
        bias=classifier.bias,
        mean=classifier.mean,
        scale=classifier.scale,
        classes=np.array(CLASSES, dtype=object),
        feature_version=np.array(FEATURE_VERSION, dtype=object),
    )

    with pytest.raises(ValueError):
        VehicleClassifier.load(str(path))

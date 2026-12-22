"""Unit tests for the appearance analysis helpers (no dataset needed)."""

import numpy as np

from scripts.analyse_appearance import centroids, leave_one_out, predict


def test_centroids_are_per_label_means():
    rows = [(21.0, 90.0, "a"), (23.0, 70.0, "a"), (25.0, 50.0, "b")]
    table = centroids(rows, ["a", "b"], use_saturation=True)
    assert np.allclose(table["a"], [22.0, 80.0])
    assert np.allclose(table["b"], [25.0, 50.0])


def test_predict_picks_the_nearest_centroid():
    table = {"a": np.array([21.0, 90.0]), "b": np.array([25.0, 50.0])}
    assert predict(np.array([21.5, 88.0]), table, ["a", "b"]) == "a"
    assert predict(np.array([25.5, 52.0]), table, ["a", "b"]) == "b"


def test_leave_one_out_is_perfect_on_separable_data():
    rows = [(21.0, 90.0, "a"), (21.2, 88.0, "a"), (25.0, 50.0, "b"), (25.3, 52.0, "b")]
    assert leave_one_out(rows, ["a", "b"], use_saturation=True) == 1.0


def test_leave_one_out_can_use_diameter_only():
    rows = [(21.0, 90.0, "a"), (21.2, 10.0, "a"), (25.0, 50.0, "b"), (25.3, 95.0, "b")]
    # Saturation would mislead here; the diameter-only view must not be confused by it.
    assert leave_one_out(rows, ["a", "b"], use_saturation=False) == 1.0

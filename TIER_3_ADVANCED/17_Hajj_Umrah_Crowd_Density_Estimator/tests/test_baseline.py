import cv2
import numpy as np
import pytest

from baseline import (
    apply_count_calibration,
    edge_density_map,
    edge_density_score,
    fit_count_calibration,
    overlay_density,
)


def textured_image(size=256, spacing=8) -> np.ndarray:
    """Synthetic image of dark stripes on a light background."""
    image = np.full((size, size, 3), 240, dtype=np.uint8)
    for y in range(0, size, spacing):
        image[y:y + 3, :, :] = 20
    return image


def test_structured_image_scores_higher_than_a_flat_one():
    flat = np.full((256, 256, 3), 128, dtype=np.uint8)
    assert edge_density_score(textured_image()) > edge_density_score(flat)


def test_more_structure_scores_higher_than_less():
    sparse = textured_image(spacing=32)
    dense = textured_image(spacing=8)
    assert edge_density_score(dense) > edge_density_score(sparse)


def test_density_map_is_float_in_unit_range():
    density = edge_density_map(textured_image())
    assert density.dtype == np.float32
    assert density.shape == (256, 256)
    assert 0.0 <= float(density.min()) <= float(density.max()) <= 1.0


def test_overlay_keeps_the_image_geometry():
    image = textured_image()
    density = edge_density_map(image)
    overlay = overlay_density(image, density, alpha=0.4)
    assert overlay.shape == image.shape
    assert overlay.dtype == np.uint8


def test_overlay_accepts_a_flat_density_field():
    image = textured_image(64, spacing=16)
    overlay = overlay_density(image, np.zeros((64, 64), dtype=np.float32))
    assert overlay.shape == image.shape


def test_empty_image_is_rejected():
    with pytest.raises(ValueError):
        edge_density_map(np.zeros((0, 0, 3), dtype=np.uint8))


def test_calibration_recovers_a_known_linear_relationship():
    scores = np.array([0.01, 0.02, 0.03, 0.05], dtype=np.float64)
    counts = 2000.0 * scores + 40.0
    calibration = fit_count_calibration(scores, counts)
    assert calibration["slope"] == pytest.approx(2000.0, rel=1e-6)
    assert calibration["intercept"] == pytest.approx(40.0, abs=1e-6)
    predicted = apply_count_calibration(scores, calibration)
    assert np.allclose(predicted, counts)


def test_calibration_predictions_are_clipped_at_zero():
    calibration = {"slope": 100.0, "intercept": -10.0}
    predicted = apply_count_calibration([0.01, 0.5], calibration)
    assert predicted[0] == pytest.approx(0.0)
    assert predicted[1] == pytest.approx(40.0)


def test_calibration_needs_at_least_two_samples():
    with pytest.raises(ValueError):
        fit_count_calibration([0.1], [10.0])


def test_calibration_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        fit_count_calibration([0.1, 0.2], [10.0])

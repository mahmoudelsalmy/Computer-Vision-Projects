"""Descriptor shape, determinism and region handling."""

from __future__ import annotations

import numpy as np
import pytest

from src import features


@pytest.fixture
def image():
    generator = np.random.default_rng(0)
    return generator.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)


def test_vector_has_the_declared_dimension(image):
    vector = features.extract_features(image)
    assert vector.shape == (features.FEATURE_DIM,)
    assert len(features.FEATURE_NAMES) == features.FEATURE_DIM
    assert np.all(np.isfinite(vector))


def test_extraction_is_deterministic(image):
    first = features.extract_features(image)
    second = features.extract_features(image.copy())
    assert np.array_equal(first, second)


def test_colour_blocks_are_normalised_histograms(image):
    vector = features.extract_features(image)
    for block in range(3):
        start = block * features.COLOUR_BINS
        segment = vector[start : start + features.COLOUR_BINS]
        assert segment.sum() == pytest.approx(1.0, abs=1e-5)

    lbp_start = features.COLOUR_BINS * 3
    lbp = vector[lbp_start : lbp_start + features.LBP_BINS]
    assert lbp.sum() == pytest.approx(1.0, abs=1e-5)


def test_a_mask_changes_the_descriptor(image):
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[:20, :] = True
    masked = features.extract_features(image, mask=mask)
    full = features.extract_features(image)
    assert masked.shape == full.shape
    assert not np.allclose(masked, full)


def test_an_empty_region_is_rejected(image):
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[0, 0] = True
    with pytest.raises(features.EmptyRegionError):
        features.extract_features(image, mask=mask)


def test_a_mismatched_mask_is_rejected(image):
    with pytest.raises(ValueError):
        features.extract_features(image, mask=np.ones((5, 5), dtype=bool))


def test_non_rgb_input_is_rejected():
    with pytest.raises(ValueError):
        features.extract_features(np.zeros((10, 10), dtype=np.uint8))


def test_hsv_conversion_matches_known_colours():
    red = np.array([[[255, 0, 0]]], dtype=np.uint8)
    green = np.array([[[0, 255, 0]]], dtype=np.uint8)
    white = np.array([[[255, 255, 255]]], dtype=np.uint8)

    assert features.rgb_to_hsv(red)[0, 0, 0] == pytest.approx(0.0, abs=1e-6)
    assert features.rgb_to_hsv(green)[0, 0, 0] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert features.rgb_to_hsv(white)[0, 0, 1] == pytest.approx(0.0, abs=1e-6)
    assert features.rgb_to_hsv(white)[0, 0, 2] == pytest.approx(1.0, abs=1e-6)


def test_gradient_of_a_ramp_is_constant():
    ramp = np.tile(np.arange(20, dtype=np.float32), (5, 1))
    gradient = features.gradient_magnitude(ramp)
    assert gradient[0, 0] == pytest.approx(1.0)
    assert gradient[-1, -1] == pytest.approx(0.0)

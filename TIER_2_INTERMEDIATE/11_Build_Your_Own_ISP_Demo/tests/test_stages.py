"""Tests for each pipeline stage in isolation."""

import numpy as np
import pytest

import cfa
import stages

PATTERNS = list(cfa.PATTERNS)
METHODS = list(stages.DEMOSAIC_METHODS)


def _smooth_scene(height=32, width=40):
    """A small deterministic scene with colour and structure."""
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    columns = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    image = np.empty((height, width, 3), dtype=np.float32)
    image[:, :, 0] = 0.15 + 0.6 * columns
    image[:, :, 1] = 0.20 + 0.5 * rows
    image[:, :, 2] = 0.35 + 0.4 * (1.0 - columns)
    image[height // 2 :, width // 2 :] = (0.85, 0.10, 0.10)
    return image


# --------------------------------------------------------------------------- #
# Black level
# --------------------------------------------------------------------------- #
def test_black_level_removes_a_known_pedestal():
    scene = _smooth_scene()
    black_level, white_level = 64.0, 1023.0
    raw = black_level + scene * (white_level - black_level)
    restored = stages.apply_black_level(raw, black_level, white_level)
    assert np.allclose(restored, scene, atol=1e-6)


def test_black_level_clips_out_of_range_samples():
    raw = np.array([[-40.0, 0.0, 128.0, 300.0]], dtype=np.float32)
    restored = stages.apply_black_level(raw, 0.0, 255.0)
    assert restored.min() == 0.0
    assert restored.max() == 1.0
    assert restored.dtype == np.float32


def test_black_level_rejects_an_inverted_range():
    with pytest.raises(ValueError):
        stages.apply_black_level(np.zeros((2, 2)), black_level=200.0, white_level=100.0)


# --------------------------------------------------------------------------- #
# Demosaic
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("method", METHODS)
def test_demosaic_recovers_a_constant_image(pattern, method):
    constant = np.full((16, 20), 0.42, dtype=np.float32)
    reconstructed = stages.demosaic(constant, pattern, method)
    assert reconstructed.shape == (16, 20, 3)
    assert np.allclose(reconstructed, 0.42, atol=1e-3)


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("method", ["bilinear", "malvar"])
def test_interpolating_demosaic_preserves_measured_samples(pattern, method):
    scene = _smooth_scene()
    raw = cfa.mosaic(scene, pattern)
    reconstructed = stages.demosaic(raw, pattern, method)
    site = cfa.channel_map(pattern, raw.shape)
    measured = np.take_along_axis(reconstructed, site[:, :, None], axis=2)[:, :, 0]
    assert np.allclose(measured, raw, atol=1e-6)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_opencv_code_mapping_matches_the_pattern(pattern):
    """A flat scene with distinct channels exposes a wrong channel assignment."""
    scene = np.zeros((8, 10, 3), dtype=np.float32)
    scene[:] = (0.80, 0.40, 0.10)
    raw = cfa.mosaic(scene, pattern)
    reconstructed = stages.demosaic(raw, pattern, "opencv")
    assert np.allclose(reconstructed[3, 4], (0.80, 0.40, 0.10), atol=0.02)


def test_opencv_codes_are_unique_per_pattern():
    codes = list(stages.OPENCV_CODES.values())
    assert len(codes) == len(set(codes)) == len(PATTERNS)


def test_nearest_and_bilinear_are_better_than_doing_nothing_on_a_ramp():
    ramp = np.tile(np.linspace(0.1, 0.9, 32, dtype=np.float32), (24, 1))
    scene = np.stack([ramp, ramp, ramp], axis=2)
    raw = cfa.mosaic(scene, "RGGB")
    nearest = stages.demosaic(raw, "RGGB", "nearest")
    bilinear = stages.demosaic(raw, "RGGB", "bilinear")
    nearest_error = np.mean(np.abs(nearest - scene))
    bilinear_error = np.mean(np.abs(bilinear - scene))
    assert bilinear_error < nearest_error


def test_unknown_demosaic_method_is_rejected():
    with pytest.raises(ValueError) as error:
        stages.demosaic(np.zeros((4, 4), dtype=np.float32), "RGGB", "bicubic")
    assert "malvar" in str(error.value)


# --------------------------------------------------------------------------- #
# White balance
# --------------------------------------------------------------------------- #
def test_gray_world_neutralises_a_gray_scene():
    scene = np.full((8, 8, 3), 0.5, dtype=np.float32) * np.array([0.6, 1.0, 1.4], dtype=np.float32)
    balanced = stages.white_balance(scene, "gray_world")
    means = balanced.reshape(-1, 3).mean(axis=0)
    assert np.max(means) - np.min(means) < 0.02


@pytest.mark.parametrize("method", ["gray_world", "white_patch", "shades_of_gray"])
def test_gains_are_anchored_on_green(method):
    scene = np.full((8, 8, 3), 0.4, dtype=np.float32) * np.array([0.7, 1.0, 1.3], dtype=np.float32)
    gains = stages.estimate_white_balance(scene, method)
    assert gains.shape == (3,)
    assert gains[1] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("method", ["white_patch", "shades_of_gray"])
def test_estimators_reduce_a_known_cast(method):
    rng = np.random.default_rng(1)
    scene = rng.uniform(0.05, 0.95, size=(16, 16, 3)).astype(np.float32)
    cast = np.clip(scene * np.array([0.55, 1.0, 1.35], dtype=np.float32), 0.0, 1.0)

    def channel_spread(image):
        means = image.reshape(-1, 3).mean(axis=0)
        return float(means.max() - means.min())

    balanced = stages.white_balance(cast, method)
    assert channel_spread(balanced) < channel_spread(cast)


def test_white_balance_none_is_a_pass_through():
    scene = _smooth_scene()
    balanced = stages.white_balance(scene, "none")
    assert np.allclose(balanced, scene, atol=1e-6)


def test_unknown_white_balance_method_is_rejected():
    with pytest.raises(ValueError):
        stages.estimate_white_balance(_smooth_scene(), "retinex")


def test_shades_of_gray_rejects_a_non_positive_order():
    with pytest.raises(ValueError):
        stages.estimate_white_balance(_smooth_scene(), "shades_of_gray", p=0.0)


# --------------------------------------------------------------------------- #
# Colour correction
# --------------------------------------------------------------------------- #
def test_identity_colour_correction_changes_nothing():
    scene = _smooth_scene()
    assert np.allclose(stages.apply_color_correction(scene), scene, atol=1e-6)
    assert np.allclose(stages.apply_color_correction(scene, np.eye(3)), scene, atol=1e-6)


def test_colour_correction_rejects_a_bad_matrix_shape():
    with pytest.raises(ValueError):
        stages.apply_color_correction(_smooth_scene(), np.ones((2, 2)))


def test_fitted_colour_correction_recovers_a_known_matrix():
    rng = np.random.default_rng(2)
    source = rng.uniform(0.05, 0.9, size=(12, 12, 3)).astype(np.float32)
    known = np.array([[1.05, 0.02, -0.01], [-0.02, 0.98, 0.03], [0.01, -0.03, 1.02]], dtype=np.float32)
    target = np.clip(source @ known.T, 0.0, 1.0)
    fitted = stages.fit_color_correction(source, target)
    assert np.allclose(fitted, known, atol=0.02)
    assert np.mean(np.abs(stages.apply_color_correction(source, fitted) - target)) < 1e-3


def test_fit_colour_correction_requires_matching_shapes():
    with pytest.raises(ValueError):
        stages.fit_color_correction(np.zeros((4, 4, 3)), np.zeros((5, 5, 3)))


# --------------------------------------------------------------------------- #
# Gamma
# --------------------------------------------------------------------------- #
def test_gamma_one_is_the_identity():
    scene = _smooth_scene()
    assert np.allclose(stages.apply_gamma(scene, 1.0), scene, atol=1e-6)


def test_gamma_encoding_stays_in_range_and_brightens_midtones():
    scene = np.array([[[0.0, 0.25, 0.5], [0.75, 0.9, 1.0]]], dtype=np.float32)
    encoded = stages.apply_gamma(scene, 1.0 / 2.2)
    assert encoded.min() >= 0.0 and encoded.max() <= 1.0
    assert encoded[0, 0, 1] > scene[0, 0, 1]
    assert encoded[0, 0, 0] == pytest.approx(0.0)
    assert encoded[0, 1, 2] == pytest.approx(1.0)


def test_gamma_rejects_a_non_positive_exponent():
    with pytest.raises(ValueError):
        stages.apply_gamma(_smooth_scene(), 0.0)


# --------------------------------------------------------------------------- #
# Sharpening
# --------------------------------------------------------------------------- #
def test_unsharp_mask_preserves_shape_and_range():
    scene = _smooth_scene()
    sharpened = stages.unsharp_mask(scene, sigma=1.0, amount=0.8)
    assert sharpened.shape == scene.shape
    assert sharpened.min() >= 0.0 and sharpened.max() <= 1.0


def test_unsharp_mask_increases_edge_contrast():
    edge = np.full((16, 16), 0.3, dtype=np.float32)
    edge[:, 8:] = 0.7
    image = np.stack([edge, edge, edge], axis=2)
    sharpened = stages.unsharp_mask(image, sigma=1.0, amount=0.8)
    original_step = np.abs(np.diff(image[8, :, 0])).max()
    sharpened_step = np.abs(np.diff(sharpened[8, :, 0])).max()
    assert sharpened_step > original_step


def test_unsharp_mask_rejects_a_non_positive_sigma():
    with pytest.raises(ValueError):
        stages.unsharp_mask(_smooth_scene(), sigma=0.0)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def test_to_uint8_quantises_and_clips():
    values = np.array([[-0.5, 0.0, 0.5, 1.0, 1.5]], dtype=np.float32)
    quantised = stages.to_uint8(values)
    assert quantised.dtype == np.uint8
    assert quantised.tolist() == [[0, 0, 128, 255, 255]]


def test_stage_statistics_reports_shape_and_channel_means():
    stats = stages.stage_statistics(_smooth_scene())
    assert stats["shape"] == (32, 40, 3)
    assert len(stats["channel_means"]) == 3


def test_fixed_white_balance_returns_the_supplied_gains():
    image = np.full((8, 8, 3), 0.4, dtype=np.float32)
    gains = stages.estimate_white_balance(image, "fixed", gains=(1.8, 1.0, 1.5))
    assert gains == pytest.approx([1.8, 1.0, 1.5])
    # Anchored on green like every other estimator, so a scaled set is equivalent.
    assert stages.estimate_white_balance(image, "fixed", gains=(3.6, 2.0, 3.0)) == pytest.approx(
        [1.8, 1.0, 1.5]
    )


def test_fixed_white_balance_applies_the_gains():
    image = np.full((4, 4, 3), 0.2, dtype=np.float32)
    balanced = stages.white_balance(image, "fixed", gains=(2.0, 1.0, 0.5))
    assert balanced[0, 0] == pytest.approx([0.4, 0.2, 0.1])


def test_fixed_white_balance_rejects_missing_or_unusable_gains():
    image = np.full((4, 4, 3), 0.2, dtype=np.float32)
    with pytest.raises(ValueError):
        stages.estimate_white_balance(image, "fixed")
    with pytest.raises(ValueError):
        stages.estimate_white_balance(image, "fixed", gains=(1.0, 1.0))
    with pytest.raises(ValueError):
        stages.estimate_white_balance(image, "fixed", gains=(1.0, 0.0, 1.0))
    with pytest.raises(ValueError):
        stages.estimate_white_balance(image, "fixed", gains=(1.0, -1.0, 1.0))

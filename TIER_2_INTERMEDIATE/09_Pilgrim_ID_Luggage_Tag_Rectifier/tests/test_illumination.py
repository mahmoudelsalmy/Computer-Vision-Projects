"""White balance estimators and contrast correction."""

from __future__ import annotations

import numpy as np
import pytest

from tagrect.illumination import (
    WB_METHODS,
    apply_local_contrast,
    channel_means,
    correct_illumination,
    flatten_illumination,
    white_balance,
)


def cast_image(blue_gain=1.35, green_gain=1.0, red_gain=0.7, level=110, size=(120, 160)):
    """A flat grey card seen through a known colour cast."""
    image = np.zeros((size[0], size[1], 3), np.float32)
    image[:, :, 0] = level * blue_gain
    image[:, :, 1] = level * green_gain
    image[:, :, 2] = level * red_gain
    return np.clip(image, 0, 255).astype(np.uint8)


def spread(image):
    blue, green, red = channel_means(image)
    means = np.array([blue, green, red])
    return float(means.max() - means.min())


@pytest.mark.parametrize("method", ["gray_world", "white_patch", "shades_of_gray"])
def test_each_estimator_reduces_a_known_colour_cast(method):
    image = cast_image()
    before = spread(image)
    corrected = white_balance(image, method=method)
    after = spread(corrected)
    assert before > 60.0
    assert after < 0.35 * before


def test_white_balance_preserves_shape_and_dtype():
    image = cast_image()
    corrected = white_balance(image, method="shades_of_gray")
    assert corrected.shape == image.shape
    assert corrected.dtype == np.uint8


def test_none_method_returns_an_unchanged_copy():
    image = cast_image()
    result = white_balance(image, method="none")
    assert np.array_equal(result, image)
    assert result is not image


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        white_balance(cast_image(), method="magic")


def test_strength_blends_between_original_and_full_correction():
    image = cast_image()
    full = white_balance(image, method="gray_world", strength=1.0)
    half = white_balance(image, method="gray_world", strength=0.5)
    assert spread(image) > spread(half) > spread(full)


def test_white_balance_keeps_a_neutral_image_neutral():
    neutral = cast_image(1.0, 1.0, 1.0)
    corrected = white_balance(neutral, method="shades_of_gray")
    assert spread(corrected) < 6.0


def test_flatten_removes_a_brightness_gradient():
    height, width = 120, 200
    gradient = np.linspace(0.45, 1.0, width, dtype=np.float32)[None, :]
    base = np.full((height, width, 3), 170.0, np.float32)
    image = np.clip(base * gradient[:, :, None], 0, 255).astype(np.uint8)
    column_means_before = image.mean(axis=(0, 2))
    flattened = flatten_illumination(image, sigma_ratio=0.2)
    column_means_after = flattened.mean(axis=(0, 2))
    assert column_means_before.std() > 20.0
    assert column_means_after.std() < 0.35 * column_means_before.std()


def test_flatten_preserves_mean_brightness():
    height, width = 120, 160
    gradient = np.linspace(0.5, 1.0, width, dtype=np.float32)[None, :]
    image = np.clip(np.full((height, width, 3), 160.0, np.float32) * gradient[:, :, None], 0, 255)
    image = image.astype(np.uint8)
    flattened = flatten_illumination(image)
    assert abs(float(flattened.mean()) - float(image.mean())) < 6.0


def test_clahe_increases_local_contrast():
    rng = np.random.default_rng(3)
    low_contrast = np.clip(128 + rng.normal(0.0, 6.0, (160, 200, 3)), 0, 255).astype(np.uint8)
    enhanced = apply_local_contrast(low_contrast, clip_limit=2.0, tiles=8)
    before = float(low_contrast.std())
    after = float(enhanced.std())
    assert after > before


def test_correct_illumination_runs_the_documented_order():
    image = cast_image()
    result = correct_illumination(
        image, white_balance_method="shades_of_gray", flatten=True, clahe=False
    )
    assert result.shape == image.shape
    assert spread(result) < 0.35 * spread(image)


def test_all_methods_are_listed():
    assert set(WB_METHODS) == {"none", "gray_world", "white_patch", "shades_of_gray"}


def test_empty_image_is_rejected():
    with pytest.raises(ValueError):
        white_balance(np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(ValueError):
        flatten_illumination(np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(ValueError):
        apply_local_contrast(np.zeros((0, 0, 3), np.uint8))

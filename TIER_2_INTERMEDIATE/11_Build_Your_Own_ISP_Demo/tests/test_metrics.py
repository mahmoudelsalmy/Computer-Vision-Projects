"""Tests for the image-quality metrics."""

import numpy as np
import pytest

import metrics


def _image(value=0.5, size=32):
    return np.full((size, size, 3), value * 255.0, dtype=np.float32)


def test_mse_and_mae_on_known_arrays():
    reference = np.zeros((2, 2, 3), dtype=np.float32)
    test = np.full((2, 2, 3), 10.0, dtype=np.float32)
    assert metrics.mse(reference, test) == pytest.approx(100.0)
    assert metrics.mean_absolute_error(reference, test) == pytest.approx(10.0)


def test_psnr_is_infinite_for_identical_images():
    image = _image()
    assert metrics.psnr(image, image) == float("inf")


def test_psnr_decreases_as_error_grows():
    reference = _image(0.5)
    small = reference + 2.0
    large = reference + 20.0
    assert metrics.psnr(reference, small) > metrics.psnr(reference, large)
    assert metrics.psnr(reference, small) == pytest.approx(20 * np.log10(255 / 2), rel=1e-6)


def test_ssim_is_one_for_identical_images():
    image = _image(0.4)
    assert metrics.ssim(image, image) == pytest.approx(1.0, abs=1e-6)


def test_ssim_falls_with_noise():
    rng = np.random.default_rng(0)
    reference = _image(0.5, size=64)
    noise = reference + rng.normal(0.0, 12.0, size=reference.shape).astype(np.float32)
    assert metrics.ssim(reference, reference + 1.0) > metrics.ssim(reference, noise)
    assert metrics.ssim(reference, noise) < 0.95


def test_ssim_rejects_a_shape_mismatch():
    with pytest.raises(ValueError):
        metrics.ssim(np.zeros((8, 8, 3)), np.zeros((8, 9, 3)))


def test_delta_e_is_zero_for_identical_images():
    image = _image(0.3)
    assert metrics.delta_e_76(image, image) == pytest.approx(0.0, abs=1e-4)


def test_delta_e_separates_black_from_white():
    black = np.zeros((4, 4, 3), dtype=np.float32)
    white = np.full((4, 4, 3), 255.0, dtype=np.float32)
    assert metrics.delta_e_76(black, white) > 90.0


def test_channel_errors_are_reported_per_channel():
    reference = np.zeros((2, 2, 3), dtype=np.float32)
    test = np.zeros((2, 2, 3), dtype=np.float32)
    test[:, :, 0] = 3.0
    test[:, :, 2] = 9.0
    errors = metrics.channel_errors(reference, test)
    assert errors == {"R": pytest.approx(3.0), "G": pytest.approx(0.0), "B": pytest.approx(9.0)}


def test_rms_contrast_is_zero_for_a_flat_image():
    assert metrics.rms_contrast(_image(0.6)) == pytest.approx(0.0, abs=1e-6)


def test_rms_contrast_matches_a_known_two_tone_image():
    image = np.zeros((10, 10, 3), dtype=np.float32)
    image[:5] = 0.2
    image[5:] = 0.6
    assert metrics.rms_contrast(image) == pytest.approx(0.2, abs=1e-6)
    assert metrics.mean_luminance(image) == pytest.approx(0.4, abs=1e-6)


def test_luma_uses_rec709_weights():
    image = np.zeros((1, 1, 3), dtype=np.float32)
    image[0, 0] = (255.0, 0.0, 0.0)
    assert metrics.luma(image)[0, 0] == pytest.approx(0.2126 * 255.0, rel=1e-5)


def test_summarise_returns_all_four_numbers():
    reference = _image(0.5)
    summary = metrics.summarise(reference, reference + 1.0)
    assert set(summary) == {"psnr_db", "ssim", "mae", "delta_e_76"}
    assert all(np.isfinite(value) for value in summary.values())

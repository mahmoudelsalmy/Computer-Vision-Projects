"""Image-quality metrics used by the benchmark (PSNR and SSIM)."""

from __future__ import annotations

import cv2
import numpy as np

SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_K1 = 0.01
SSIM_K2 = 0.03


def _as_float_grey(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.astype(np.float64)


def psnr(reference: np.ndarray, test: np.ndarray, mask: np.ndarray | None = None, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB over the masked region."""
    reference = reference.astype(np.float64)
    test = test.astype(np.float64)
    if reference.shape != test.shape:
        raise ValueError("reference and test must have the same shape")
    difference = reference - test
    if mask is None:
        mse = float(np.mean(difference ** 2))
    else:
        if mask.shape != reference.shape[:2]:
            raise ValueError("mask must match the image height and width")
        selected = difference[mask]
        if selected.size == 0:
            return float("nan")
        mse = float(np.mean(selected ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def ssim(
    reference: np.ndarray,
    test: np.ndarray,
    mask: np.ndarray | None = None,
    data_range: float = 255.0,
) -> float:
    """Mean structural similarity over the masked region (Gaussian window)."""
    reference = _as_float_grey(reference)
    test = _as_float_grey(test)
    if reference.shape != test.shape:
        raise ValueError("reference and test must have the same shape")

    c1 = (SSIM_K1 * data_range) ** 2
    c2 = (SSIM_K2 * data_range) ** 2
    window = (SSIM_WINDOW, SSIM_WINDOW)

    mu_reference = cv2.GaussianBlur(reference, window, SSIM_SIGMA)
    mu_test = cv2.GaussianBlur(test, window, SSIM_SIGMA)
    mu_reference_sq = mu_reference ** 2
    mu_test_sq = mu_test ** 2
    mu_product = mu_reference * mu_test

    sigma_reference_sq = cv2.GaussianBlur(reference * reference, window, SSIM_SIGMA) - mu_reference_sq
    sigma_test_sq = cv2.GaussianBlur(test * test, window, SSIM_SIGMA) - mu_test_sq
    sigma_product = cv2.GaussianBlur(reference * test, window, SSIM_SIGMA) - mu_product

    numerator = (2.0 * mu_product + c1) * (2.0 * sigma_product + c2)
    denominator = (mu_reference_sq + mu_test_sq + c1) * (sigma_reference_sq + sigma_test_sq + c2)
    ssim_map = numerator / denominator

    if mask is None:
        return float(ssim_map.mean())
    if mask.shape != ssim_map.shape:
        raise ValueError("mask must match the image height and width")
    selected = ssim_map[mask]
    if selected.size == 0:
        return float("nan")
    return float(selected.mean())

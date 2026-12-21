"""Similarity measures used by the benchmark."""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Single-channel view of an image, as float64."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.astype(np.float64)


def ssim(first: np.ndarray, second: np.ndarray, sigma: float = 1.5) -> float:
    """Mean structural similarity of two same-sized images.

    Implements the standard formulation (Wang et al., 2004): local means,
    variances and covariance over an 11x11 Gaussian window, with the usual
    stabilising constants for an 8-bit dynamic range. Reported on grayscale,
    which is what the court structure lives in.
    """
    a = to_gray(first)
    b = to_gray(second)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")

    window = int(round(sigma * 7)) | 1  # 11 for the default sigma
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_a = cv2.GaussianBlur(a, (window, window), sigma)
    mu_b = cv2.GaussianBlur(b, (window, window), sigma)
    mu_aa = mu_a * mu_a
    mu_bb = mu_b * mu_b
    mu_ab = mu_a * mu_b

    var_a = cv2.GaussianBlur(a * a, (window, window), sigma) - mu_aa
    var_b = cv2.GaussianBlur(b * b, (window, window), sigma) - mu_bb
    cov_ab = cv2.GaussianBlur(a * b, (window, window), sigma) - mu_ab

    numerator = (2 * mu_ab + c1) * (2 * cov_ab + c2)
    denominator = (mu_aa + mu_bb + c1) * (var_a + var_b + c2)
    return float(np.mean(numerator / denominator))


def line_mask_f1(predicted: np.ndarray, reference: np.ndarray,
                 tolerance_px: float = 2.0) -> float:
    """F1 score between two line masks, allowing a small positional tolerance.

    A predicted line pixel counts as correct when it lies within
    ``tolerance_px`` of a reference line pixel, and vice versa, so a line drawn
    one pixel off is not counted as a miss.
    """
    pred = _as_mask(predicted)
    ref = _as_mask(reference)
    if not pred.any() and not ref.any():
        return 1.0
    if not pred.any() or not ref.any():
        return 0.0
    distance_to_ref = cv2.distanceTransform(255 - ref * 255, cv2.DIST_L2, 3)
    distance_to_pred = cv2.distanceTransform(255 - pred * 255, cv2.DIST_L2, 3)
    precision = float(np.mean(distance_to_ref[pred > 0] <= tolerance_px))
    recall = float(np.mean(distance_to_pred[ref > 0] <= tolerance_px))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _as_mask(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return (image > 127).astype(np.uint8)

"""Clipping and dynamic-range statistics.

These helpers are shared by the command-line report and by the benchmark, so the
numbers in the README and the numbers printed by the tool come from the same
definitions.

Definitions used throughout
---------------------------
Clipped pixel
    A pixel with any channel at or above ``HIGH`` (250 of 255) is clipped in the
    highlights; a pixel with any channel at or below ``LOW`` (5) is clipped in
    the shadows.
Code window
    A pixel is counted as showing detail when its luminance code lies strictly
    inside ``(LOW, HIGH)``.
Range in stops
    ``log2(p99 / p1)`` of a radiance or luminance distribution, over the pixels
    that show detail. Reported in stops because that is the unit exposure
    brackets are counted in.
"""

from __future__ import annotations

import numpy as np

from .io import luminance

LOW_CODE = 5
HIGH_CODE = 250
DETAIL_LOW = 6
DETAIL_HIGH = 249


def clipping_fractions(codes: np.ndarray, low: int = LOW_CODE, high: int = HIGH_CODE) -> dict:
    """Fraction of pixels clipped in the highlights and in the shadows.

    ``codes`` is an ``(H, W, 3)`` ``uint8`` array. A pixel counts once even when
    several channels clip.
    """
    codes = np.asarray(codes)
    if codes.ndim != 3 or codes.shape[2] != 3:
        raise ValueError("clipping_fractions expects an (H, W, 3) image")
    total = float(codes.shape[0] * codes.shape[1])
    high_mask = np.any(codes >= high, axis=2)
    low_mask = np.any(codes <= low, axis=2)
    return {
        "clipped_high": float(high_mask.sum()) / total,
        "clipped_low": float(low_mask.sum()) / total,
    }


def detail_mask(codes: np.ndarray, low: int = DETAIL_LOW, high: int = DETAIL_HIGH) -> np.ndarray:
    """Boolean mask of pixels whose luminance code lies inside the detail window."""
    lum = luminance(np.asarray(codes, dtype=np.float32))
    return (lum > float(low)) & (lum < float(high))


def range_in_stops(values: np.ndarray, mask: np.ndarray | None = None, low: float = 1.0,
                   high: float = 99.0, min_pixels: int = 32) -> float:
    """``log2`` ratio between the ``high`` and ``low`` percentiles of ``values``.

    Returns ``nan`` when fewer than ``min_pixels`` pixels are selected or when the
    distribution has no positive spread, so a caller cannot mistake an undefined
    range for a real one.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool).ravel()]
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size < min_pixels:
        return float("nan")
    lo = float(np.percentile(values, low))
    hi = float(np.percentile(values, high))
    if lo <= 0.0 or hi <= lo:
        return float("nan")
    return float(np.log2(hi / lo))


def log_error_stats(estimate: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Error of a radiance estimate against a reference, in stops.

    The estimate is first divided by the median ratio to the reference, so the
    two are compared up to one global scale. That is the correct comparison for
    a radiometric merge, whose absolute scale is set by the camera constant and
    is not observable from the bracket alone.
    """
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if estimate.shape != reference.shape:
        raise ValueError("estimate and reference must have the same shape")
    valid = np.isfinite(estimate) & np.isfinite(reference) & (estimate > 0) & (reference > 0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if valid.sum() < 32:
        return {"log_rmse": float("nan"), "scale": float("nan"), "pixels": int(valid.sum())}
    ratio = estimate[valid] / reference[valid]
    scale = float(np.median(ratio))
    if not np.isfinite(scale) or scale <= 0.0:
        return {"log_rmse": float("nan"), "scale": float("nan"), "pixels": int(valid.sum())}
    error = np.log2(ratio / scale)
    return {
        "log_rmse": float(np.sqrt(np.mean(error ** 2))),
        "log_bias": float(np.mean(error)),
        "scale": scale,
        "pixels": int(valid.sum()),
    }


def psnr(reference_codes: np.ndarray, test_codes: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB between two 8-bit images."""
    reference = np.asarray(reference_codes, dtype=np.float64)
    test = np.asarray(test_codes, dtype=np.float64)
    if reference.shape != test.shape:
        raise ValueError("psnr expects two images of the same shape")
    mse = float(np.mean((reference - test) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))

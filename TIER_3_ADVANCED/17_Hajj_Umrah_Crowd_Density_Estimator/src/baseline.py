"""Classical edge-density baseline, kept as an explicitly labelled reference.

This is the original approach shipped with the project: run Canny edge
detection, blur the binary edge map into a smooth field, colour-map it and blend
it over the photo. It responds to texture, not to people. Fences, prayer-rug
patterns, marquees and paving joints raise the score as readily as a crowd does,
and it has no notion of scale, so it cannot separate a distant dense crowd from
a nearby sparse one.

It is retained because it is cheap, deterministic and useful as a lower bound:
the trained density model in this project is measured against it on the same
held-out images (see ``evaluate.py``). The raw score is not a count. To compare
it with a count it has to be calibrated by a linear fit on the training split,
and that calibrated form is what the results tables report.
"""

from __future__ import annotations

import cv2
import numpy as np

CANNY_LOW = 40
CANNY_HIGH = 120
BLUR_SIGMA = 25.0


def edge_density_map(
    image_bgr: np.ndarray,
    canny_low: int = CANNY_LOW,
    canny_high: int = CANNY_HIGH,
    blur_sigma: float = BLUR_SIGMA,
) -> np.ndarray:
    """Blurred Canny edge map, float32 in ``[0, 1]``."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("empty image passed to edge_density_map")
    if image_bgr.ndim == 2:
        gray = image_bgr
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, canny_low, canny_high)
    return cv2.GaussianBlur(
        edges.astype(np.float32) / 255.0, (0, 0), sigmaX=blur_sigma
    )


def edge_density_score(image_bgr: np.ndarray, **kwargs) -> float:
    """Scalar edge-density proxy: the mean of the blurred edge map."""
    return float(edge_density_map(image_bgr, **kwargs).mean())


def overlay_density(
    image_bgr: np.ndarray,
    density: np.ndarray,
    alpha: float = 0.35,
    percentile: float | None = 99.0,
) -> np.ndarray:
    """Colour-map a density field and blend it over the image.

    ``percentile`` rescales the field before colour mapping so a single bright
    pixel does not flatten the display. Pass ``None`` to normalise by the
    maximum instead.
    """
    density = np.asarray(density, dtype=np.float32)
    if percentile is None:
        peak = float(density.max())
    else:
        peak = float(np.percentile(density, percentile))
    peak = peak if peak > 1e-6 else 1.0
    scaled = np.uint8(np.clip(255.0 * density / peak, 0, 255))
    heat = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(image_bgr, 1.0 - alpha, heat, alpha, 0)


def fit_count_calibration(scores, counts) -> dict:
    """Least-squares linear map from proxy score to count, fitted on train data."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    if scores.shape != counts.shape:
        raise ValueError("scores and counts must have the same length")
    if scores.size < 2:
        raise ValueError("need at least two samples to fit a calibration")
    design = np.stack([scores, np.ones_like(scores)], axis=1)
    (slope, intercept), *_ = np.linalg.lstsq(design, counts, rcond=None)
    return {"slope": float(slope), "intercept": float(intercept)}


def apply_count_calibration(scores, calibration: dict) -> np.ndarray:
    """Apply a fitted calibration, clipped at zero because counts are non-negative."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    predicted = calibration["slope"] * scores + calibration["intercept"]
    return np.clip(predicted, 0.0, None)

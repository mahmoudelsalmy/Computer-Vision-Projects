"""Hand-crafted colour and texture descriptors for the classical baseline.

The descriptor is deliberately simple and fully deterministic:

* an HSV histogram (16 bins per channel, 48 values),
* a local-binary-pattern histogram of the green channel (256 values),
* eight summary statistics (mean and standard deviation of H, S, V, the
  gradient magnitude mean and standard deviation, the covered-pixel fraction
  and the mean intensity).

``extract_features`` accepts an optional boolean region mask, which is how the
background-bias probe in :mod:`src.stress` measures the two image regions
separately.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

COLOUR_BINS = 16
LBP_BINS = 256
N_SUMMARY = 8

FEATURE_DIM = COLOUR_BINS * 3 + LBP_BINS + N_SUMMARY

FEATURE_NAMES: Tuple[str, ...] = tuple(
    [f"h_hist_{i}" for i in range(COLOUR_BINS)]
    + [f"s_hist_{i}" for i in range(COLOUR_BINS)]
    + [f"v_hist_{i}" for i in range(COLOUR_BINS)]
    + [f"lbp_{i}" for i in range(LBP_BINS)]
    + [
        "h_mean",
        "s_mean",
        "v_mean",
        "h_std",
        "s_std",
        "v_std",
        "grad_mean",
        "grad_std",
    ]
)


class EmptyRegionError(ValueError):
    """Raised when a region mask leaves too few pixels to describe."""


def _as_float(rgb: np.ndarray) -> np.ndarray:
    array = np.asarray(rgb, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got shape {array.shape}")
    return array / 255.0


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB to HSV conversion with all channels in ``[0, 1]``."""
    array = _as_float(rgb)
    red, green, blue = array[..., 0], array[..., 1], array[..., 2]
    maximum = array.max(axis=-1)
    minimum = array.min(axis=-1)
    delta = maximum - minimum
    safe_delta = np.where(delta > 1e-8, delta, 1.0)

    hue = np.zeros_like(maximum)
    red_case = ((green - blue) / safe_delta) % 6.0
    green_case = ((blue - red) / safe_delta) + 2.0
    blue_case = ((red - green) / safe_delta) + 4.0
    hue = np.where(maximum == red, red_case, np.where(maximum == green, green_case, blue_case))
    hue = np.where(delta > 1e-8, hue / 6.0, 0.0)

    saturation = np.where(maximum > 1e-8, delta / np.where(maximum > 1e-8, maximum, 1.0), 0.0)
    return np.stack([hue, saturation, maximum], axis=-1)


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Forward-difference gradient magnitude of a 2-D float array."""
    gray = np.asarray(gray, dtype=np.float32)
    if gray.ndim != 2:
        raise ValueError("gradient_magnitude expects a 2-D array")
    if min(gray.shape) < 2:
        return np.zeros_like(gray)
    dx = np.zeros_like(gray)
    dy = np.zeros_like(gray)
    dx[:, :-1] = gray[:, 1:] - gray[:, :-1]
    dy[:-1, :] = gray[1:, :] - gray[:-1, :]
    return np.hypot(dx, dy)


def lbp_histogram(gray: np.ndarray, bins: int = LBP_BINS, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Histogram of 8-neighbour local binary pattern codes."""
    gray = np.asarray(gray, dtype=np.float32)
    if gray.ndim != 2:
        raise ValueError("lbp_histogram expects a 2-D array")
    if min(gray.shape) < 3:
        return np.zeros(bins, dtype=np.float32)

    centre = gray[1:-1, 1:-1]
    code = np.zeros(centre.shape, dtype=np.uint8)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    height, width = gray.shape
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = gray[1 + dy : height - 1 + dy, 1 + dx : width - 1 + dx]
        code |= ((neighbour >= centre).astype(np.uint8) << bit)

    if mask is not None:
        inner = np.asarray(mask, dtype=bool)[1:-1, 1:-1]
        if inner.shape != code.shape:
            raise ValueError("mask must match the image shape")
        values = code[inner]
    else:
        values = code.ravel()

    if values.size == 0:
        return np.zeros(bins, dtype=np.float32)
    histogram = np.bincount(values, minlength=256).astype(np.float32)
    if bins != 256:
        grouped = np.zeros(bins, dtype=np.float32)
        edges = np.linspace(0, 256, bins + 1).astype(int)
        for index in range(bins):
            grouped[index] = histogram[edges[index] : edges[index + 1]].sum()
        histogram = grouped
    total = histogram.sum()
    return histogram / total if total > 0 else histogram


def extract_features(
    rgb: np.ndarray,
    mask: Optional[np.ndarray] = None,
    min_pixels: int = 16,
) -> np.ndarray:
    """Descriptor of the pixels selected by ``mask`` (``None`` means all pixels).

    Raises :class:`EmptyRegionError` when the region holds fewer than
    ``min_pixels`` pixels, so a probe that asks for "background only" cannot
    quietly describe an empty set of pixels.
    """
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got shape {rgb.shape}")

    if mask is None:
        selection = np.ones(rgb.shape[:2], dtype=bool)
    else:
        selection = np.asarray(mask, dtype=bool)
        if selection.shape != rgb.shape[:2]:
            raise ValueError("mask must match the image height and width")
    if int(selection.sum()) < min_pixels:
        raise EmptyRegionError(
            f"region holds {int(selection.sum())} pixels, fewer than the {min_pixels} required"
        )

    hsv = rgb_to_hsv(rgb)
    parts = []
    for channel in range(3):
        values = hsv[..., channel][selection]
        histogram, _ = np.histogram(values, bins=COLOUR_BINS, range=(0.0, 1.0))
        histogram = histogram.astype(np.float32)
        total = histogram.sum()
        parts.append(histogram / total if total > 0 else histogram)

    gray = rgb.astype(np.float32).mean(axis=2) / 255.0
    parts.append(lbp_histogram(gray, mask=selection))

    gradient = gradient_magnitude(gray)
    summary = np.array(
        [
            float(hsv[..., 0][selection].mean()),
            float(hsv[..., 1][selection].mean()),
            float(hsv[..., 2][selection].mean()),
            float(hsv[..., 0][selection].std()),
            float(hsv[..., 1][selection].std()),
            float(hsv[..., 2][selection].std()),
            float(gradient[selection].mean()),
            float(gradient[selection].std()),
        ],
        dtype=np.float32,
    )
    parts.append(summary)

    vector = np.concatenate(parts).astype(np.float32)
    if vector.shape != (FEATURE_DIM,):  # pragma: no cover - guards the layout
        raise AssertionError(f"feature vector has shape {vector.shape}, expected ({FEATURE_DIM},)")
    if not np.all(np.isfinite(vector)):
        raise AssertionError("feature vector contains non-finite values")
    return vector

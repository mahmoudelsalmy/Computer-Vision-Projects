"""Radiometric merge of an exposure bracket into a linear radiance map.

The merge follows Debevec & Malik (1997). Each frame is decoded to linear light
with the sRGB curve, divided by its own exposure time to give an estimate of the
scene radiance, and the estimates are averaged with a weight that falls off near
the ends of the 8-bit range, where the sensor is least trustworthy:

``w(z) = exp(-16 (z - 0.5)^2)`` for ``z`` in ``[0, 1]``, set to zero at or below
``clip_low`` (0.02, about 5/255) and at or above ``clip_high`` (0.98, about
250/255). Frames whose pixels are saturated or crushed therefore contribute
nothing there, and the merged value comes from the exposures that recorded the
pixel properly.

Where every frame is clipped (a pixel brighter than the darkest frame can hold,
or darker than the brightest frame can hold), the merge falls back to the single
frame whose value sits closest to the middle of the range. The result is bounded
but carries no detail there; the fallback fraction is reported so the caller can
see how much of the frame is in that state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .io import codes_to_linear

DEFAULT_CLIP_LOW = 0.02
DEFAULT_CLIP_HIGH = 0.98
_EPS = 1e-12


@dataclass
class MergeResult:
    """Radiance map and merge diagnostics."""

    radiance: np.ndarray
    fallback_fraction: float
    weight_share: list
    times: np.ndarray

    def summary(self) -> dict:
        positive = self.radiance[self.radiance > 0]
        return {
            "fallback_fraction": self.fallback_fraction,
            "weight_share": [float(v) for v in self.weight_share],
            "radiance_min": float(np.min(positive)) if positive.size else 0.0,
            "radiance_max": float(np.max(self.radiance)),
            "radiance_range_stops": float(
                np.log2(float(np.max(positive)) / float(np.min(positive)))
            )
            if positive.size
            else float("nan"),
        }


def debevec_weight(z: np.ndarray, clip_low: float = DEFAULT_CLIP_LOW,
                   clip_high: float = DEFAULT_CLIP_HIGH) -> np.ndarray:
    """Debevec & Malik confidence weight for normalised code values ``z``."""
    z = np.asarray(z, dtype=np.float32)
    weight = np.exp(-16.0 * (z - 0.5) ** 2).astype(np.float32)
    weight[(z <= clip_low) | (z >= clip_high)] = 0.0
    return weight


def merge_bracket(codes: Sequence[np.ndarray], times: Sequence[float],
                  clip_low: float = DEFAULT_CLIP_LOW,
                  clip_high: float = DEFAULT_CLIP_HIGH) -> MergeResult:
    """Merge ``uint8`` RGB frames taken at the given exposure ``times``.

    Parameters
    ----------
    codes:
        Frames as ``(H, W, 3)`` ``uint8`` RGB arrays, all the same size.
    times:
        Exposure time of each frame in seconds, in the same order.
    clip_low, clip_high:
        Normalised code values at or below/above which a frame is treated as
        carrying no usable information.

    Returns
    -------
    MergeResult
        Radiance map in linear units (proportional to scene radiance, with the
        camera constant folded in) plus the fraction of channel values that fell
        back to a single frame.
    """
    if len(codes) != len(times):
        raise ValueError("merge_bracket needs one exposure time per frame")
    if len(codes) < 2:
        raise ValueError("merge_bracket needs at least two frames")
    times = np.asarray(times, dtype=np.float64)
    if np.any(~np.isfinite(times)) or np.any(times <= 0.0):
        raise ValueError("exposure times must be positive and finite")

    shapes = {np.asarray(frame).shape for frame in codes}
    if len(shapes) != 1:
        raise ValueError(f"all frames must share one shape, got {sorted(shapes)}")

    height, width = np.asarray(codes[0]).shape[:2]
    numerator = np.zeros((height, width, 3), dtype=np.float64)
    denominator = np.zeros((height, width, 3), dtype=np.float64)

    # Fallback accumulators: the frame whose code is closest to the middle of the
    # range, used only where no frame carries usable information.
    best_distance = np.full((height, width, 3), np.inf, dtype=np.float64)
    best_estimate = np.zeros((height, width, 3), dtype=np.float64)
    weight_totals = np.zeros(len(codes), dtype=np.float64)

    for index, (frame, time) in enumerate(zip(codes, times)):
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("merge_bracket expects (H, W, 3) RGB frames")
        z = frame.astype(np.float32) / 255.0
        linear = codes_to_linear(frame).astype(np.float64)
        estimate = linear / float(time)
        weight = debevec_weight(z, clip_low, clip_high).astype(np.float64)

        numerator += weight * estimate
        denominator += weight
        weight_totals[index] = float(weight.sum())

        distance = np.abs(z.astype(np.float64) - 0.5)
        closer = distance < best_distance
        best_distance = np.where(closer, distance, best_distance)
        best_estimate = np.where(closer, estimate, best_estimate)

    covered = denominator > 0.0
    radiance = np.where(covered, numerator / np.maximum(denominator, _EPS), best_estimate)
    radiance = radiance.astype(np.float32)
    radiance[~np.isfinite(radiance)] = 0.0

    fallback_fraction = float(1.0 - covered.mean())
    total_weight = weight_totals.sum()
    share = (
        [float(v / total_weight) for v in weight_totals]
        if total_weight > 0
        else [0.0 for _ in weight_totals]
    )
    return MergeResult(
        radiance=radiance,
        fallback_fraction=fallback_fraction,
        weight_share=share,
        times=times,
    )

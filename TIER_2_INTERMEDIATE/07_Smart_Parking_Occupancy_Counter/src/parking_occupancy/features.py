"""Per-bay handcrafted features.

Features are computed on a :class:`FrameContext`, which prepares the grayscale
image, its Canny edge map and its gradient magnitude once per frame. Extracting
one bay therefore costs a handful of masked reductions instead of a full-frame
edge pass, which keeps a hundred-bay pipeline cheap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .rois import BayRoi

DEFAULT_CANNY_LOW = 60
DEFAULT_CANNY_HIGH = 140

#: Feature order used by the score model and by calibration files.
FEATURE_NAMES: tuple[str, ...] = ("edge_density", "gradient_mean", "intensity_std", "intensity_p90")


class FrameError(ValueError):
    """Raised when a frame cannot be interpreted as an image."""


@dataclass(frozen=True)
class BayFeatures:
    """Features measured inside one bay polygon.

    ``edge_density`` is the share of pixels in the bay that Canny marks as
    edges, ``gradient_mean`` the mean Sobel magnitude, ``intensity_std`` the
    grayscale spread and ``intensity_p90`` the 90th intensity percentile. The
    four together separate a painted, textured empty bay from a smooth, bright
    or dark vehicle body better than edge density alone, and all of them are
    cheap, explainable and free of learned parameters.
    """

    bay_id: str
    edge_density: float
    gradient_mean: float
    intensity_std: float
    intensity_p90: float
    mask_area: int

    def as_vector(self, names: Sequence[str] = FEATURE_NAMES) -> list[float]:
        return [float(getattr(self, name)) for name in names]

    def to_dict(self) -> dict:
        payload = {"bay_id": self.bay_id, "mask_area": self.mask_area}
        payload.update({name: round(float(getattr(self, name)), 6) for name in FEATURE_NAMES})
        return payload


class FrameContext:
    """A frame prepared for repeated per-bay feature extraction."""

    def __init__(self, frame: np.ndarray, canny_low: int = DEFAULT_CANNY_LOW,
                 canny_high: int = DEFAULT_CANNY_HIGH) -> None:
        gray = to_gray(frame)
        self.frame_shape: tuple[int, int] = (int(gray.shape[0]), int(gray.shape[1]))
        self.gray = gray
        self.edges = cv2.Canny(gray, canny_low, canny_high)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        self.gradient = cv2.magnitude(grad_x, grad_y)

    def features(self, roi: BayRoi) -> BayFeatures:
        mask = roi.mask(self.frame_shape)
        area = int(np.count_nonzero(mask))
        if area == 0:  # pragma: no cover - roi.mask already rejects this
            raise FrameError(f"bay {roi.bay_id!r}: empty mask")
        pixels = self.gray[mask]
        return BayFeatures(
            bay_id=roi.bay_id,
            edge_density=float(np.count_nonzero(self.edges[mask]) / area),
            gradient_mean=float(self.gradient[mask].mean()),
            intensity_std=float(pixels.std()),
            intensity_p90=float(np.percentile(pixels, 90)),
            mask_area=area,
        )


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR, BGRA or grayscale frame to an 8-bit grayscale image."""
    if frame is None:
        raise FrameError("frame is None")
    array = np.asarray(frame)
    if array.size == 0:
        raise FrameError("frame is empty")
    if array.dtype != np.uint8:
        if not np.issubdtype(array.dtype, np.number):
            raise FrameError(f"frame has non-numeric dtype {array.dtype}")
        array = cv2.convertScaleAbs(array)
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[2] == 1:
        return array[:, :, 0]
    if array.ndim == 3 and array.shape[2] in (3, 4):
        return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    raise FrameError(f"frame has unsupported shape {array.shape}")


def extract_features(frame: np.ndarray, roi: BayRoi,
                     canny_low: int = DEFAULT_CANNY_LOW,
                     canny_high: int = DEFAULT_CANNY_HIGH) -> BayFeatures:
    """Convenience wrapper that prepares the frame for a single bay."""
    return FrameContext(frame, canny_low, canny_high).features(roi)

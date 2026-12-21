"""Circle detection on overhead coin images.

The algorithm is the one the baseline used: convert to grey, median blur, then a
gradient Hough transform. It is kept unchanged so that measured results describe
this specific pipeline; only the packaging and validation around it are new.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np


class ImageReadError(ValueError):
    """Raised when an image file cannot be decoded."""


@dataclass(frozen=True)
class DetectionParams:
    """Parameters of the blur and Hough stages.

    ``dp`` is the inverse accumulator resolution, ``min_dist`` the minimum
    centre separation in pixels, ``param1`` the Canny high threshold and
    ``param2`` the accumulator threshold (lower finds more, weaker circles).
    """

    blur_ksize: int = 5
    dp: float = 1.2
    min_dist: float = 35.0
    param1: float = 100.0
    param2: float = 35.0
    min_radius: int = 12
    max_radius: int = 180

    def __post_init__(self) -> None:
        if self.blur_ksize < 1 or self.blur_ksize % 2 == 0:
            raise ValueError(f"blur_ksize must be a positive odd integer, got {self.blur_ksize}")
        if self.dp <= 0:
            raise ValueError(f"dp must be positive, got {self.dp}")
        if self.min_dist < 0:
            raise ValueError(f"min_dist must not be negative, got {self.min_dist}")
        if self.min_radius < 1:
            raise ValueError(f"min_radius must be at least 1, got {self.min_radius}")
        if self.max_radius <= self.min_radius:
            raise ValueError(
                f"max_radius ({self.max_radius}) must exceed min_radius ({self.min_radius})"
            )


DEFAULT_PARAMS = DetectionParams()


@dataclass(frozen=True)
class Circle:
    """A detected circle in pixel coordinates."""

    x: int
    y: int
    radius: int

    @property
    def diameter_px(self) -> float:
        return 2.0 * float(self.radius)


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR, raising ``ImageReadError`` when it cannot be decoded."""
    path = Path(path)
    if not path.is_file():
        raise ImageReadError(f"image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageReadError(f"image could not be decoded: {path}")
    if image.size == 0:
        raise ImageReadError(f"image is empty: {path}")
    return image


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single channel grey image, accepting grey or BGR input."""
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"unsupported image shape {image.shape}")


def preprocess(image: np.ndarray, params: DetectionParams = DEFAULT_PARAMS) -> np.ndarray:
    """Grey conversion followed by the median blur used before the Hough stage."""
    gray = to_gray(image)
    return cv2.medianBlur(gray, params.blur_ksize)


def detect_circles(
    image: np.ndarray,
    params: DetectionParams = DEFAULT_PARAMS,
) -> List[Circle]:
    """Detect circular coin candidates.

    Returns circles sorted by vertical then horizontal position, so output is
    deterministic for a given image and parameter set.
    """
    if image is None or image.size == 0:
        raise ValueError("image is empty")
    blurred = preprocess(image, params)
    found = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=params.dp,
        minDist=params.min_dist,
        param1=params.param1,
        param2=params.param2,
        minRadius=params.min_radius,
        maxRadius=params.max_radius,
    )
    if found is None:
        return []
    circles = [
        Circle(x=int(x), y=int(y), radius=int(r))
        for x, y, r in np.round(found[0]).astype(int)
    ]
    circles.sort(key=lambda c: (c.y, c.x))
    return circles


def draw_circles(
    image: np.ndarray,
    circles: Sequence[Circle],
    color: tuple = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of ``image`` with the given circles outlined."""
    output = image.copy()
    for circle in circles:
        cv2.circle(output, (circle.x, circle.y), circle.radius, color, thickness)
    return output

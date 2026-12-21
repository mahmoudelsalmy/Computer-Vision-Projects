"""Image loading and illumination normalisation shared by detection and scoring.

Bubble filling is measured on a binary ink mask. A plain adaptive threshold
hollows out filled bubbles, because the local mean inside a dark disc is
itself dark, so the disc centre is not classified as ink. Dividing the image
by a heavily blurred copy of itself removes the illumination gradient instead,
after which a single global threshold separates ink from paper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DEFAULT_INK_THRESHOLD = 0.72
DEFAULT_BACKGROUND_SIGMA = 0.030


def load_image(path) -> np.ndarray:
    """Read an image from disk, raising a clear error when it is missing or unreadable."""
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        raise ValueError(f"Could not decode image file: {path}")
    if image.size == 0:
        raise ValueError(f"Image file is empty: {path}")
    return image


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def flatten(gray: np.ndarray, sigma_fraction: float = DEFAULT_BACKGROUND_SIGMA) -> np.ndarray:
    """Divide the image by its own blurred background so paper reads as 1.0."""
    sigma = max(3.0, sigma_fraction * max(gray.shape[:2]))
    source = gray.astype(np.float32)
    background = cv2.GaussianBlur(source, (0, 0), sigma)
    background = np.maximum(background, 1.0)
    return np.clip(source / background, 0.0, 1.5)


def binarize(
    gray: np.ndarray,
    threshold: float = DEFAULT_INK_THRESHOLD,
    sigma_fraction: float = DEFAULT_BACKGROUND_SIGMA,
) -> np.ndarray:
    """Return a 0/255 mask that is 255 where the sheet carries ink."""
    normalized = flatten(gray, sigma_fraction)
    return np.where(normalized < threshold, 255, 0).astype(np.uint8)


def dilate_ink(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)

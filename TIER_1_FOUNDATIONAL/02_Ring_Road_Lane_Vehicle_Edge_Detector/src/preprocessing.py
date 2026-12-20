"""Preprocessing stages of the lane-marking detector.

Grayscale conversion, Gaussian blur, Canny edge detection and the trapezoidal
region of interest (ROI) that restricts edge search to the road surface ahead
of the camera.
"""

from __future__ import annotations

import cv2
import numpy as np

# ROI geometry as fractions of the frame size. The trapezoid starts below the
# horizon and widens towards the bottom of the frame: the area where lane
# markings are expected for a camera mounted near the centre of the lane.
ROI_TOP_Y = 0.58
ROI_TOP_LEFT_X = 0.43
ROI_TOP_RIGHT_X = 0.57
ROI_BOTTOM_LEFT_X = 0.08
ROI_BOTTOM_RIGHT_X = 0.95

BLUR_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150


def validate_frame(frame: np.ndarray) -> np.ndarray:
    """Return ``frame`` unchanged, or raise if it cannot be processed."""
    if frame is None:
        raise ValueError("frame is None")
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"frame must be a numpy array, got {type(frame).__name__}")
    if frame.size == 0:
        raise ValueError("frame is empty")
    if frame.ndim not in (2, 3):
        raise ValueError(f"frame must be 2-D or 3-D, got shape {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"frame must have dtype uint8, got {frame.dtype}")
    return frame


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR frame to single-channel grayscale.

    A frame that is already single-channel is returned as a copy.
    """
    frame = validate_frame(frame)
    if frame.ndim == 2:
        return frame.copy()
    if frame.shape[2] == 1:
        return frame[:, :, 0].copy()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def blur(gray: np.ndarray, kernel: tuple[int, int] = BLUR_KERNEL) -> np.ndarray:
    """Suppress sensor noise before edge detection."""
    return cv2.GaussianBlur(gray, kernel, 0)


def detect_edges(
    gray: np.ndarray, low: int = CANNY_LOW, high: int = CANNY_HIGH
) -> np.ndarray:
    """Return a binary Canny edge map."""
    return cv2.Canny(gray, low, high)


def roi_vertices(width: int, height: int) -> np.ndarray:
    """Vertices of the trapezoidal ROI, clockwise from the bottom left."""
    return np.array(
        [
            [int(ROI_BOTTOM_LEFT_X * width), height],
            [int(ROI_TOP_LEFT_X * width), int(ROI_TOP_Y * height)],
            [int(ROI_TOP_RIGHT_X * width), int(ROI_TOP_Y * height)],
            [int(ROI_BOTTOM_RIGHT_X * width), height],
        ],
        dtype=np.int32,
    )


def roi_mask(shape: tuple[int, int], vertices: np.ndarray | None = None) -> np.ndarray:
    """Binary mask (uint8, 0/255) of the ROI for an image of ``shape``."""
    height, width = shape[:2]
    if vertices is None:
        vertices = roi_vertices(width, height)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(vertices, dtype=np.int32)], 255)
    return mask


def apply_roi(edges: np.ndarray, vertices: np.ndarray | None = None) -> np.ndarray:
    """Keep edge pixels inside the ROI and zero everything else."""
    mask = roi_mask(edges.shape, vertices)
    return cv2.bitwise_and(edges, mask)


def preprocess(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the full preprocessing chain.

    Returns ``(gray, edges, roi_edges)``: the grayscale frame, the full Canny
    edge map and the edge map restricted to the ROI.
    """
    gray = to_grayscale(frame)
    blurred = blur(gray)
    edges = detect_edges(blurred)
    return gray, edges, apply_roi(edges)

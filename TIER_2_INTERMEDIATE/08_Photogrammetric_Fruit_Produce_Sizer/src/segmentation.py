"""Colour segmentation of produce on a calibrated plane.

Segmentation runs on the metric rectified image produced by
``calibration.Calibration.rectify``. Working in rectified metric space means
that morphological kernel sizes and area thresholds are expressed in
millimetres, so the same settings apply at any camera distance and at any
camera tilt.

The segmenter is deliberately classical and colour-based: produce is isolated by
hue/saturation/value ranges, cleaned up morphologically, optionally split where
items touch, and filtered by area and solidity. It assumes a background that
differs in hue from the produce and reasonably diffuse lighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# OpenCV hue is 0-179. Each profile is a list of (lower, upper) HSV triples.
COLOR_PROFILES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "yellow": [((18, 45, 55), (36, 255, 255))],
    "orange": [((8, 60, 70), (20, 255, 255))],
    "red": [((0, 60, 55), (7, 255, 255)), ((172, 60, 55), (179, 255, 255))],
    "green": [((36, 45, 35), (85, 255, 255))],
    "purple": [((125, 35, 40), (165, 255, 255))],
    "brown": [((6, 60, 30), (18, 255, 190))],
}

DEFAULT_COLORS: Tuple[str, ...] = ("yellow", "orange", "red", "green", "purple")


class SegmentationError(RuntimeError):
    """Raised when segmentation cannot be configured."""


@dataclass
class SegmentationResult:
    mask: np.ndarray
    labels: np.ndarray
    contours: List[np.ndarray] = field(default_factory=list)
    item_labels: List[int] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.contours)


def resolve_colors(colors: Iterable[str]) -> List[str]:
    resolved: List[str] = []
    for name in colors:
        key = str(name).strip().lower()
        if not key:
            continue
        if key not in COLOR_PROFILES:
            known = ", ".join(sorted(COLOR_PROFILES))
            raise SegmentationError(f"unknown colour profile '{name}'; known profiles: {known}")
        resolved.append(key)
    if not resolved:
        raise SegmentationError("at least one colour profile is required")
    return resolved


def build_mask(
    image_bgr: np.ndarray,
    colors: Sequence[str] = DEFAULT_COLORS,
    saturation_min: Optional[int] = None,
) -> np.ndarray:
    """Binary mask of pixels whose hue falls inside the selected profiles."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for name in resolve_colors(colors):
        for lower, upper in COLOR_PROFILES[name]:
            low = np.array(lower, dtype=np.uint8)
            high = np.array(upper, dtype=np.uint8)
            if saturation_min is not None:
                low[1] = max(int(low[1]), int(saturation_min))
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
    return mask


def _find_peaks(distance: np.ndarray, min_distance_px: float) -> List[Tuple[int, int]]:
    """Candidate item centres from a distance transform.

    The upper half of the distance range is taken as one seed region per item:
    a convex item, including a long one, keeps a single connected ridge, while
    two touching items are separated by a saddle that falls below the
    threshold. Seeds closer together than ``min_distance_px`` are merged.
    """
    peak_value = float(distance.max())
    if peak_value <= 0:
        return []
    threshold = max(0.5 * peak_value, 0.5 * min_distance_px)
    seeds = (distance >= threshold).astype(np.uint8)
    count, seed_labels = cv2.connectedComponents(seeds)
    merged: List[Tuple[int, int]] = []
    for index in range(1, count):
        ys, xs = np.nonzero(seed_labels == index)
        if len(xs) == 0:
            continue
        candidate = (int(round(xs.mean())), int(round(ys.mean())))
        if all(
            np.hypot(candidate[0] - other[0], candidate[1] - other[1]) >= min_distance_px
            for other in merged
        ):
            merged.append(candidate)
    return merged


def _split_touching_items(
    mask: np.ndarray, min_distance_px: float
) -> Tuple[np.ndarray, int]:
    """Separate items that touch, using a distance transform and watershed.

    Returns the watershed labels (0 for background) and the number of labels.
    Each connected component is handled on its own so that a small item next to
    a large one is not swallowed by a global threshold.
    """
    count, components = cv2.connectedComponents(mask)
    labels = np.zeros(mask.shape, np.int32)
    next_label = 1
    for index in range(1, count):
        rows = np.any(components == index, axis=1)
        cols = np.any(components == index, axis=0)
        if not rows.any() or not cols.any():
            continue
        y0, y1 = int(np.argmax(rows)), int(len(rows) - np.argmax(rows[::-1]))
        x0, x1 = int(np.argmax(cols)), int(len(cols) - np.argmax(cols[::-1]))
        window = components[y0:y1, x0:x1]
        blob = (window == index).astype(np.uint8) * 255
        distance = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        target = labels[y0:y1, x0:x1]
        peaks = _find_peaks(distance, min_distance_px)
        if len(peaks) <= 1:
            target[blob > 0] = next_label
            next_label += 1
            continue
        markers = np.zeros(blob.shape, np.int32)
        for position, (px, py) in enumerate(peaks):
            markers[py, px] = position + 2
        watershed_input = cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR)
        cv2.watershed(watershed_input, markers)
        local = np.where(markers > 1, markers, 0)
        for value in np.unique(local):
            if value <= 0:
                continue
            target[local == value] = next_label
            next_label += 1
    return labels, next_label - 1


def segment(
    image_bgr: np.ndarray,
    px_per_mm: float,
    colors: Sequence[str] = DEFAULT_COLORS,
    min_area_mm2: float = 150.0,
    min_solidity: float = 0.55,
    open_radius_mm: float = 1.5,
    close_radius_mm: float = 3.0,
    split_touching: bool = True,
    exclude_mask: Optional[np.ndarray] = None,
) -> SegmentationResult:
    """Segment produce in a metric rectified image.

    Parameters
    ----------
    image_bgr:
        Rectified image in which one pixel spans ``1 / px_per_mm`` millimetres.
    px_per_mm:
        Pixel density of the rectified image.
    colors:
        Colour profiles to include.
    min_area_mm2:
        Smallest accepted item area in square millimetres.
    min_solidity:
        Smallest accepted ratio of contour area to convex-hull area. Partly
        occluded items fall below it and are rejected rather than reported with
        a biased size.
    split_touching:
        Split touching items with a watershed on the distance transform.
    exclude_mask:
        Optional mask of regions to ignore, such as the reference marker.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise SegmentationError("empty image")
    if px_per_mm <= 0:
        raise ValueError("px_per_mm must be positive")
    mask = build_mask(image_bgr, colors=colors)
    if exclude_mask is not None:
        if exclude_mask.shape[:2] != mask.shape[:2]:
            raise SegmentationError("exclude_mask shape does not match the image")
        mask[exclude_mask > 0] = 0
    open_px = max(1, int(round(open_radius_mm * px_per_mm)))
    close_px = max(1, int(round(close_radius_mm * px_per_mm)))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1, 2 * open_px + 1))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    if split_touching:
        labels, _ = _split_touching_items(mask, min_distance_px=max(2.0, 2.0 * px_per_mm))
    else:
        _, labels = cv2.connectedComponents(mask)
        labels = labels.astype(np.int32)

    min_area_px = max(1.0, min_area_mm2 * px_per_mm * px_per_mm)
    contours: List[np.ndarray] = []
    item_labels: List[int] = []
    for value in np.unique(labels):
        if value <= 0:
            continue
        component = (labels == value).astype(np.uint8)
        component = cv2.morphologyEx(component, cv2.MORPH_OPEN, kernel_open)
        component_contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not component_contours:
            continue
        contour = max(component_contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < min_area_px:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0 or area / hull_area < min_solidity:
            continue
        contours.append(contour)
        item_labels.append(int(value))
    return SegmentationResult(mask=mask, labels=labels, contours=contours, item_labels=item_labels)


def marker_exclusion_mask(
    calibration, image_shape: Sequence[int], margin_px: int = 6
) -> Optional[np.ndarray]:
    """Mask covering the reference marker, so it is never measured as produce."""
    corners = getattr(calibration, "corners_px", None)
    if corners is None or np.allclose(np.asarray(corners), 0):
        return None
    mask = np.zeros((int(image_shape[0]), int(image_shape[1])), np.uint8)
    polygon = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
    if margin_px > 0:
        mask = cv2.dilate(mask, np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8))
    return mask

"""Bubble grid extraction from a rectified sheet.

The template supplies expected bubble positions, but a printed sheet can be
shifted, scaled or stretched by the printer and the camera. The grid is
therefore located in the rectified image itself: bubble-sized circular
contours are detected, matched to the expected positions, and used in place of
the template positions when enough of them are found.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import imageops

MIN_MATCHED_RATIO = 0.90
MAX_OFFSET_FRACTION = 0.35
DEFAULT_INNER_RATIO = 0.72


@dataclass
class GridResult:
    """Bubble cells actually used for scoring."""

    cells: List[Dict]
    source: str
    matched_ratio: float
    bubble_count: int
    offset: Tuple[float, float]


def binarize(gray: np.ndarray, threshold: float = imageops.DEFAULT_INK_THRESHOLD) -> np.ndarray:
    """Ink mask after illumination flattening, so filled bubbles stay solid."""
    return imageops.binarize(gray, threshold=threshold)


def detect_bubbles(binary: np.ndarray, expected_radius: float) -> List[Tuple[float, float, float]]:
    """Return (x, y, radius) for bubble-sized circular contours."""
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.25 * np.pi * expected_radius ** 2
    max_area = 4.0 * np.pi * expected_radius ** 2
    found: List[Tuple[float, float, float]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.72:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if not 0.60 * expected_radius <= radius <= 1.50 * expected_radius:
            continue
        found.append((float(cx), float(cy), float(radius)))

    merged: List[Tuple[float, float, float]] = []
    for cx, cy, radius in sorted(found, key=lambda item: (item[1], item[0])):
        for index, (mx, my, mr) in enumerate(merged):
            if np.hypot(cx - mx, cy - my) < 0.6 * expected_radius:
                merged[index] = ((mx + cx) / 2.0, (my + cy) / 2.0, (mr + radius) / 2.0)
                break
        else:
            merged.append((cx, cy, radius))
    return merged


def locate_grid(
    gray: np.ndarray,
    geometry: Dict,
    refine: bool = True,
    min_matched_ratio: float = MIN_MATCHED_RATIO,
) -> GridResult:
    """Match detected bubbles to template cells and return the cells to score."""
    expected_radius = geometry["radius"]
    template_cells = [dict(cell) for cell in geometry["cells"]]
    tolerance = MAX_OFFSET_FRACTION * min(geometry["row_pitch"], geometry["choice_pitch"])

    bubbles = detect_bubbles(binarize(gray), expected_radius)
    if not bubbles:
        return GridResult(
            cells=template_cells,
            source="template",
            matched_ratio=0.0,
            bubble_count=0,
            offset=(0.0, 0.0),
        )

    points = np.array([[b[0], b[1]] for b in bubbles], dtype=np.float32)
    radii = np.array([b[2] for b in bubbles], dtype=np.float32)

    matched: List[Dict] = []
    matched_radii: List[float] = []
    offsets: List[Tuple[float, float]] = []
    for cell in template_cells:
        cx, cy = cell["center"]
        distances = np.hypot(points[:, 0] - cx, points[:, 1] - cy)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= tolerance:
            matched.append(
                {
                    "question": cell["question"],
                    "choice": cell["choice"],
                    "center": (float(points[nearest, 0]), float(points[nearest, 1])),
                    "radius": float(radii[nearest]),
                }
            )
            matched_radii.append(float(radii[nearest]))
            offsets.append((float(points[nearest, 0] - cx), float(points[nearest, 1] - cy)))

    matched_ratio = len(matched) / float(len(template_cells))
    if not offsets:
        offset = (0.0, 0.0)
    else:
        offset = (float(np.median([o[0] for o in offsets])), float(np.median([o[1] for o in offsets])))

    if refine and matched_ratio >= min_matched_ratio:
        return GridResult(
            cells=matched,
            source="detected",
            matched_ratio=matched_ratio,
            bubble_count=len(bubbles),
            offset=offset,
        )

    return GridResult(
        cells=template_cells,
        source="template",
        matched_ratio=matched_ratio,
        bubble_count=len(bubbles),
        offset=offset,
    )


def manual_grid_cells(
    geometry: Dict,
    origin: Tuple[float, float],
    cell_size: Tuple[float, float],
    questions: Optional[int] = None,
    choices: Optional[int] = None,
) -> List[Dict]:
    """Build cells from hand-supplied coordinates for difficult scans.

    Coordinates are in canonical pixels: origin is the centre of the first
    bubble of the first question, cell_size is the horizontal and vertical
    distance between neighbouring bubbles.
    """
    questions = geometry["questions"] if questions is None else questions
    choices = geometry["choices"] if choices is None else choices
    x0, y0 = origin
    step_x, step_y = cell_size
    cells: List[Dict] = []
    for question in range(questions):
        for choice in range(choices):
            cells.append(
                {
                    "question": question,
                    "choice": choice,
                    "center": (x0 + choice * step_x, y0 + question * step_y),
                    "radius": geometry["radius"],
                }
            )
    return cells

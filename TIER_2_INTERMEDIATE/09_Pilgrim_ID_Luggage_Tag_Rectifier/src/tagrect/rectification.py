"""Perspective rectification of a tag quadrilateral."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry import (
    ID_CARD_ASPECT,
    canonical_size,
    is_convex,
    order_quad,
    orient_landscape,
    polygon_area,
    side_lengths,
)

MIN_SIDE_PX = 8.0
MIN_AREA_PX = 400.0


def validate_quad(quad: Iterable[Sequence[float]]) -> np.ndarray:
    """Check that a quadrilateral can be warped, and return it ordered.

    Raises ``ValueError`` when the corners are collinear, repeated, too short
    to carry any resolution, or too small to be a tag.
    """
    ordered = order_quad(quad)
    if not is_convex(ordered):
        raise ValueError("Quadrilateral is not convex and cannot be rectified.")
    shortest = min(side_lengths(ordered))
    if shortest < MIN_SIDE_PX:
        raise ValueError(
            f"Quadrilateral side is only {shortest:.1f} px; need at least {MIN_SIDE_PX:.0f} px."
        )
    if polygon_area(ordered) < MIN_AREA_PX:
        raise ValueError(
            f"Quadrilateral area is only {polygon_area(ordered):.0f} px^2; "
            f"need at least {MIN_AREA_PX:.0f} px^2."
        )
    return ordered


def warp_to_canonical(
    image: np.ndarray,
    quad: Iterable[Sequence[float]],
    aspect: float = ID_CARD_ASPECT,
    width: Optional[int] = None,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray]:
    """Warp the quadrilateral to a canonical landscape canvas.

    Returns ``(warped, (width, height), transform)``. The output width follows
    the measured card width so the warp does not throw resolution away; the
    height is set by ``aspect``.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot rectify an empty image.")
    ordered = orient_landscape(validate_quad(quad))
    out_width, out_height = canonical_size(ordered, aspect=aspect, width=width)
    destination = np.array(
        [
            [0.0, 0.0],
            [out_width - 1.0, 0.0],
            [out_width - 1.0, out_height - 1.0],
            [0.0, out_height - 1.0],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(ordered, destination)
    warped = cv2.warpPerspective(
        image,
        transform,
        (out_width, out_height),
        flags=cv2.INTER_CUBIC,
        borderMode=border_mode,
    )
    return warped, (out_width, out_height), transform


def estimate_aspect(quad: Iterable[Sequence[float]], low: float = 1.2, high: float = 2.6) -> float:
    """Aspect ratio implied by the quadrilateral itself, clamped.

    Only useful when the true card shape is unknown; a fixed canonical aspect
    is more accurate, because perspective foreshortening biases the measured
    side lengths.
    """
    top, right, bottom, left = side_lengths(quad)
    vertical = 0.5 * (left + right)
    if vertical <= 0:
        raise ValueError("Quadrilateral has zero height.")
    measured = 0.5 * (top + bottom) / vertical
    if measured < 1.0:
        measured = 1.0 / measured
    return float(np.clip(measured, low, high))

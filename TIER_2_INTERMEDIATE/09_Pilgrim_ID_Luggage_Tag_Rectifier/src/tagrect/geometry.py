"""Quadrilateral geometry helpers shared by detection and rectification."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np

# ISO/IEC 7810 ID-1 (85.60 mm x 53.98 mm), the shape used by ID cards and by
# the printed luggage tags this project targets.
ID_CARD_ASPECT = 85.6 / 53.98


def as_quad(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Return ``points`` as a float32 array of shape ``(4, 2)``."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise ValueError("A quadrilateral needs exactly four (x, y) points.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Quadrilateral coordinates must be finite.")
    return pts.astype(np.float32)


def polygon_area(quad: Iterable[Sequence[float]]) -> float:
    """Absolute area of a quadrilateral, in squared pixels."""
    pts = as_quad(quad).astype(np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def is_convex(quad: Iterable[Sequence[float]], tolerance: float = 1e-6) -> bool:
    """True when the four vertices form a convex, non-degenerate polygon."""
    pts = as_quad(quad).astype(np.float64)
    crosses = []
    for index in range(4):
        a, b, c = pts[index], pts[(index + 1) % 4], pts[(index + 2) % 4]
        crosses.append(
            (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        )
    crosses = np.asarray(crosses)
    scale = max(1.0, float(np.abs(crosses).max()))
    if np.any(np.abs(crosses) < tolerance * scale):
        return False
    return bool(np.all(crosses > 0) or np.all(crosses < 0))


def order_quad(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left.

    Sorting by angle around the centroid works for any in-plane rotation,
    unlike the sum/difference shortcut which breaks past 45 degrees. The
    first vertex is then chosen as the one closest to the image origin so the
    labelling is stable across calls.
    """
    pts = as_quad(points).astype(np.float64)
    if len(np.unique(np.round(pts, 4), axis=0)) != 4:
        raise ValueError("Quadrilateral points must be four distinct locations.")

    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    pts = pts[np.argsort(angles)]

    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if signed_area < 0:
        pts = pts[::-1]

    start = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)
    return pts.astype(np.float32)


def orient_landscape(quad: Iterable[Sequence[float]]) -> np.ndarray:
    """Rotate the labelling so the longer side pair is horizontal.

    A card photographed sideways must still warp to a landscape canvas; this
    keeps the output orientation deterministic.
    """
    pts = order_quad(quad)
    top, right, bottom, left = side_lengths(pts)
    if 0.5 * (left + right) > 0.5 * (top + bottom):
        pts = np.roll(pts, -1, axis=0)
    return pts


def side_lengths(quad: Iterable[Sequence[float]]) -> Tuple[float, float, float, float]:
    """Return ``(top, right, bottom, left)`` edge lengths for an ordered quad."""
    pts = as_quad(quad).astype(np.float64)
    lengths = []
    for index in range(4):
        delta = pts[(index + 1) % 4] - pts[index]
        lengths.append(float(np.hypot(delta[0], delta[1])))
    return lengths[0], lengths[1], lengths[2], lengths[3]


def quad_aspect(quad: Iterable[Sequence[float]]) -> float:
    """Width-over-height ratio implied by an ordered quadrilateral."""
    top, right, bottom, left = side_lengths(quad)
    vertical = 0.5 * (left + right)
    if vertical <= 0.0:
        return 0.0
    return 0.5 * (top + bottom) / vertical


def rectangularity(quad: Iterable[Sequence[float]]) -> float:
    """How close opposite sides are in length, in ``(0, 1]``.

    A perspective-warped rectangle keeps opposite sides roughly equal, so a
    low value is a strong hint that the candidate is not a card.
    """
    top, right, bottom, left = side_lengths(quad)
    horizontal = min(top, bottom) / max(top, bottom, 1e-6)
    vertical = min(left, right) / max(left, right, 1e-6)
    return float(min(1.0, 0.5 * (horizontal + vertical)))


def canonical_size(
    quad: Iterable[Sequence[float]],
    aspect: float = ID_CARD_ASPECT,
    width: int | None = None,
    min_width: int = 64,
    max_width: int = 1600,
) -> Tuple[int, int]:
    """Output ``(width, height)`` for the rectified canvas.

    The width follows the measured horizontal extent of the quadrilateral so
    resolution is preserved, while the height is fixed by the canonical
    aspect ratio.
    """
    if aspect <= 0:
        raise ValueError("Aspect ratio must be positive.")
    top, _, bottom, _ = side_lengths(quad)
    if width is None:
        width = int(round(0.5 * (top + bottom)))
    width = int(np.clip(width, min_width, max_width))
    height = max(1, int(round(width / aspect)))
    return width, height

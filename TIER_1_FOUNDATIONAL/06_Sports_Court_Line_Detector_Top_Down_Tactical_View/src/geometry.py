"""Quadrilateral handling and planar homography estimation.

The court is planar, so a single projective transform maps a photograph of it
onto the canonical top-down canvas. Everything in this module works in image
pixels unless a docstring says otherwise.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

import court

#: A quadrilateral smaller than this fraction of the frame is treated as a
#: spurious detection, and one larger than the upper bound as a degenerate fit.
MIN_QUAD_AREA_FRACTION = 0.02
MAX_QUAD_AREA_FRACTION = 0.98


class CourtGeometryError(ValueError):
    """Raised when four points cannot define a usable court quadrilateral."""


def order_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return four points in a consistent cyclic order, starting top-left.

    Points are sorted by their angle around the centroid, which stays correct
    for a strongly rotated or perspective-skewed quadrilateral where a
    sum/difference rule would pair the wrong corners. The cycle is then rotated
    so that it starts at the corner nearest the image origin.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise CourtGeometryError(f"expected four 2-D points, got shape {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise CourtGeometryError("corner coordinates must be finite")
    gaps = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(gaps, np.inf)
    if gaps.min() < 1e-6:
        raise CourtGeometryError("corner points must be four distinct locations")

    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    order = np.argsort(angles)
    ordered = pts[order]
    start_index = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start_index, axis=0).astype(np.float32)


def canvas_assignments(points: Sequence[Sequence[float]]):
    """Yield the two plausible corner-to-canvas correspondences for a quad.

    A quad's cyclic corner order says nothing about which pair of opposite edges
    are the baselines, and perspective makes image edge length an unreliable
    guide: a strongly rotated view can show a sideline longer than the far
    baseline. So both axis choices are offered and the caller scores them
    against the court model. Each yield is ``(ordered_corners, homography)``.

    The two options differ by a 90 degree rotation of the corner list, which
    swaps which image edge is treated as the 23.77 m length.
    """
    quad = order_corners(points)
    for shift in (0, 1):
        ordered = np.roll(quad, -shift, axis=0).astype(np.float32)
        yield ordered, homography_from_quads(ordered, court.canvas_corner_points())


def polygon_area(quad: np.ndarray) -> float:
    """Absolute area of a polygon given its vertices."""
    pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def is_convex(quad: np.ndarray) -> bool:
    """True when the vertices are in convex position with a consistent turn."""
    pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 4:
        return False
    edges = np.roll(pts, -1, axis=0) - pts
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    scale = np.linalg.norm(pts - pts.mean(axis=0), axis=1).max() ** 2
    if scale <= 0:
        return False
    # Allow near-collinear vertices, reject sign flips.
    tolerance = 1e-6 * scale
    return bool(np.all(cross > -tolerance) or np.all(cross < tolerance))


def quad_iou(first: np.ndarray, second: np.ndarray, canvas_shape: tuple[int, int] | None = None) -> float:
    """Intersection over union of two quadrilaterals, rasterised."""
    if canvas_shape is None:
        all_points = np.vstack([np.asarray(first).reshape(-1, 2), np.asarray(second).reshape(-1, 2)])
        width = int(np.ceil(all_points[:, 0].max())) + 2
        height = int(np.ceil(all_points[:, 1].max())) + 2
        canvas_shape = (max(height, 2), max(width, 2))
    height, width = canvas_shape
    masks = []
    for quad in (first, second):
        mask = np.zeros((height, width), dtype=np.uint8)
        pts = np.round(np.asarray(quad, dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        masks.append(mask)
    intersection = int(np.count_nonzero(masks[0] & masks[1]))
    union = int(np.count_nonzero(masks[0] | masks[1]))
    if union == 0:
        return 0.0
    return intersection / union


def validate_quad(
    quad: np.ndarray,
    image_shape: tuple[int, int] | None = None,
    min_area_fraction: float = MIN_QUAD_AREA_FRACTION,
    max_area_fraction: float = MAX_QUAD_AREA_FRACTION,
) -> np.ndarray:
    """Check a quadrilateral and return it ordered TL, TR, BR, BL.

    Rejects degenerate shapes: repeated or collinear corners, non-convex
    vertex order, and areas outside the accepted fraction of the frame.
    """
    ordered = order_corners(quad)
    if not is_convex(ordered):
        raise CourtGeometryError("corner points are not in convex position")
    sides = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    if np.any(sides < 8.0):
        raise CourtGeometryError("quadrilateral has a side shorter than 8 px")
    area = polygon_area(ordered)
    # Reject slivers: four nearly collinear lines still intersect, and their
    # "quadrilateral" has almost no area for its extent.
    if area < 0.02 * float(sides.max()) ** 2:
        raise CourtGeometryError("quadrilateral is degenerate (area too small for its extent)")
    if image_shape is not None:
        frame_area = float(image_shape[0] * image_shape[1])
        fraction = polygon_area(ordered) / frame_area
        if fraction < min_area_fraction:
            raise CourtGeometryError(f"quadrilateral covers only {fraction:.3f} of the frame")
        if fraction > max_area_fraction:
            raise CourtGeometryError(f"quadrilateral covers {fraction:.3f} of the frame")
    return ordered


def homography_from_quads(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """Homography mapping ``source`` corners onto ``destination`` corners."""
    src = np.asarray(source, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(destination, dtype=np.float64).reshape(-1, 2)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise CourtGeometryError("homography needs exactly four correspondences")
    matrix = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    if not np.all(np.isfinite(matrix)):
        raise CourtGeometryError("homography is not finite")
    return matrix.astype(np.float64)


def court_homography(corners: Sequence[Sequence[float]],
                     pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE) -> np.ndarray:
    """Homography from image pixels to the canonical top-down canvas.

    Corners are taken in the order given, after being put in a consistent cyclic
    order: corner 0 maps to the canvas top-left, corner 1 to the top-right, and
    so on. Callers that do not know which edge is a baseline should use
    :func:`canvas_assignments`.
    """
    ordered = order_corners(corners)
    return homography_from_quads(ordered, court.canvas_corner_points(pixels_per_metre))


def apply_homography(matrix: np.ndarray, points: Sequence[Sequence[float]]) -> np.ndarray:
    """Project 2-D points through a homography."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    projected = cv2.perspectiveTransform(pts, matrix.astype(np.float64))
    return projected.reshape(-1, 2)


def mean_reprojection_error(matrix: np.ndarray,
                            source: Sequence[Sequence[float]],
                            destination: Sequence[Sequence[float]]) -> float:
    """Mean Euclidean distance in pixels between projected and target points."""
    projected = apply_homography(matrix, source)
    target = np.asarray(destination, dtype=np.float64).reshape(-1, 2)
    if projected.shape != target.shape:
        raise CourtGeometryError("source and destination must have the same number of points")
    return float(np.mean(np.linalg.norm(projected - target, axis=1)))


def image_to_court_points(matrix: np.ndarray,
                          points: Sequence[Sequence[float]],
                          pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE) -> np.ndarray:
    """Map image pixels to court coordinates in metres.

    ``matrix`` must map image pixels to the canonical canvas drawn at
    ``pixels_per_metre``.
    """
    if pixels_per_metre <= 0:
        raise CourtGeometryError("pixels_per_metre must be positive")
    canvas_points = apply_homography(matrix, points)
    return canvas_points / float(pixels_per_metre)

"""Locate the four corners of an ID card or luggage tag in a photograph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .errors import DetectionError
from .geometry import (
    ID_CARD_ASPECT,
    as_quad,
    is_convex,
    order_quad,
    orient_landscape,
    polygon_area,
    quad_aspect,
    rectangularity,
    side_lengths,
)

# Aspect ratios a tag is allowed to have before the labelling is normalised.
DEFAULT_ASPECT_RANGE = (1.1, 2.8)

# A card always differs in brightness or colour from the surface it lies on.
MIN_CONTRAST = 0.08


@dataclass
class DetectionResult:
    """A detected tag quadrilateral and the evidence behind it."""

    quad: np.ndarray
    method: str
    score: float
    area_ratio: float
    fill_ratio: float
    contrast: float
    detail: float = 0.0
    refined: bool = False

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "score": round(float(self.score), 4),
            "area_ratio": round(float(self.area_ratio), 4),
            "fill_ratio": round(float(self.fill_ratio), 4),
            "contrast": round(float(self.contrast), 4),
            "detail": round(float(self.detail), 4),
            "refined": bool(self.refined),
        }


def _adaptive_edges(channel: np.ndarray) -> np.ndarray:
    """Canny with thresholds derived from the channel median."""
    blurred = cv2.GaussianBlur(channel, (5, 5), 0)
    median = float(np.median(blurred))
    lower = int(max(0.0, 0.66 * median))
    upper = int(min(255.0, 1.33 * median))
    return cv2.Canny(blurred, lower, max(upper, lower + 1))


def _binary_maps(image: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Build the edge and threshold maps the detector searches in.

    Three families are used because each fails on a different scene. Luminance
    Canny handles low-contrast card edges on a plain surface. Per-channel Canny
    catches boundaries that differ in colour but not in brightness, which is
    the case where a coloured header band blends into a dark surface and the
    luminance edge is missing. Otsu gives a closed card outline only when the
    card is clearly brighter or darker than everything around it.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    gray_edges = cv2.morphologyEx(
        _adaptive_edges(gray), cv2.MORPH_CLOSE, kernel, iterations=2
    )
    colour_edges = None
    for channel in cv2.split(image):
        current = _adaptive_edges(channel)
        colour_edges = current if colour_edges is None else cv2.bitwise_or(colour_edges, current)
    colour_edges = cv2.morphologyEx(colour_edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2)
    return [
        ("luminance-edges", gray_edges),
        ("colour-edges", colour_edges),
        ("bright-region", otsu),
        ("dark-region", cv2.bitwise_not(otsu)),
    ]


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Strongest Scharr response across the colour channels.

    Taking the maximum over channels keeps colour-only boundaries visible,
    which is what separates a coloured card edge from a dark surface.
    """
    magnitude = np.zeros(image.shape[:2], dtype=np.float32)
    for channel in cv2.split(image):
        smooth = cv2.GaussianBlur(channel, (3, 3), 0)
        gx = cv2.Scharr(smooth, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(smooth, cv2.CV_32F, 0, 1)
        magnitude = np.maximum(magnitude, cv2.magnitude(gx, gy))
    return magnitude


def _flood_candidates(
    image: np.ndarray, percentiles: Sequence[float] = (50.0, 60.0, 70.0, 80.0, 90.0)
) -> List[np.ndarray]:
    """Candidate contours from the complement of the border-connected surface.

    The card is a closed region whose boundary stops a flood fill that spreads
    from the frame border across weak-gradient pixels. This recovers the card
    as one object even when an internal boundary (a header band, a photo box)
    is stronger than part of the outer edge, which is where contour maps alone
    tend to return a fragment. The percentiles give the flood a few tolerance
    levels, because the edge strength around a card varies with the lighting.
    """
    magnitude = _gradient_magnitude(image)
    height, width = magnitude.shape
    contours: List[np.ndarray] = []

    for percentile in percentiles:
        threshold = max(6.0, float(np.percentile(magnitude, percentile)))
        passable = (magnitude < threshold).astype(np.uint8)
        _, labels = cv2.connectedComponents(passable, connectivity=4)
        border_labels = set(labels[0, :].tolist())
        border_labels.update(labels[height - 1, :].tolist())
        border_labels.update(labels[:, 0].tolist())
        border_labels.update(labels[:, width - 1].tolist())
        border_labels.discard(0)
        if not border_labels:
            continue
        background = np.isin(labels, list(border_labels)).astype(np.uint8)
        card = 1 - background
        card = cv2.morphologyEx(card, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, component, stats, _ = cv2.connectedComponentsWithStats(card, 8)
        if count <= 1:
            continue
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (component == largest).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if found:
            contours.append(max(found, key=cv2.contourArea))
    return contours


def _quad_from_contour(contour: np.ndarray) -> Optional[np.ndarray]:
    """Approximate a contour with a convex quadrilateral, if one fits."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None
    for epsilon in np.linspace(0.01, 0.08, 8):
        approx = cv2.approxPolyDP(contour, float(epsilon) * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _contrast_between(gray: np.ndarray, quad: np.ndarray, grow: float = 6.0) -> float:
    """Mean absolute brightness difference between the card and a ring around it."""
    height, width = gray.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    inside = float(cv2.mean(gray, mask=mask)[0])

    outer = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(outer, np.round(quad).astype(np.int32), 255)
    outer = cv2.dilate(outer, np.ones((3, 3), np.uint8), iterations=int(round(grow)))
    ring = cv2.subtract(outer, mask)
    if cv2.countNonZero(ring) < 50:
        return 0.0
    outside = float(cv2.mean(gray, mask=ring)[0])
    return abs(inside - outside) / 255.0


def _interior_detail(edges: np.ndarray, quad: np.ndarray) -> float:
    """Fraction of the quad's interior covered by edges, saturating at 0.03.

    A tag carries printed text, a portrait box and a border, so its interior is
    far busier than the surface around it. A plain table or wall that passes the
    geometric checks does not produce this signal.
    """
    height, width = edges.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    area = int(cv2.countNonZero(mask))
    if area < 100:
        return 0.0
    edge_pixels = int(cv2.countNonZero(cv2.bitwise_and(edges, mask)))
    return min(1.0, (edge_pixels / float(area)) / 0.03)


def _border_penalty(quad: np.ndarray, shape: Tuple[int, int], margin: float = 4.0) -> float:
    """Down-weight quads whose corners sit on the frame border.

    The region *outside* a card is itself a closed shape with a four-point
    approximation, and it can be the largest candidate in the frame. Its
    corners land on the frame border, so penalising that keeps it from winning.
    """
    height, width = shape
    distances = np.minimum(
        np.minimum(quad[:, 0], width - 1 - quad[:, 0]),
        np.minimum(quad[:, 1], height - 1 - quad[:, 1]),
    )
    return 0.25 if float(distances.min()) < margin else 1.0


def _bilinear(magnitude: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample a float image at sub-pixel coordinates with edge clamping."""
    height, width = magnitude.shape
    xs = np.clip(xs, 0.0, width - 1.001)
    ys = np.clip(ys, 0.0, height - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    dx = xs - x0
    dy = ys - y0
    return (
        magnitude[y0, x0] * (1 - dx) * (1 - dy)
        + magnitude[y0, x1] * dx * (1 - dy)
        + magnitude[y1, x0] * (1 - dx) * dy
        + magnitude[y1, x1] * dx * dy
    )


def _fit_line_robust(points: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Least-squares line through points, refitted once without outliers."""
    if points.shape[0] < 6:
        return None
    centre = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centre, full_matrices=False)
    normal = np.array([-vh[0][1], vh[0][0]])
    residual = (points - centre) @ normal
    tolerance = float(np.median(np.abs(residual))) * 3.0 + 0.35
    keep = np.abs(residual) <= tolerance
    if keep.sum() < 6:
        return None
    refit = points[keep]
    centre = refit.mean(axis=0)
    _, _, vh = np.linalg.svd(refit - centre, full_matrices=False)
    return centre, vh[0]


def _line_intersection(first, second) -> Optional[np.ndarray]:
    (point_a, direction_a), (point_b, direction_b) = first, second
    denominator = direction_a[0] * direction_b[1] - direction_a[1] * direction_b[0]
    if abs(denominator) < 1e-9:
        return None
    delta = point_b - point_a
    scale = (delta[0] * direction_b[1] - delta[1] * direction_b[0]) / denominator
    return point_a + scale * direction_a


def _side_support(
    magnitude: np.ndarray,
    quad: np.ndarray,
    samples: int = 32,
    tolerance: float = 1.5,
) -> float:
    """Mean gradient magnitude along the four sides of a quad.

    Sampling with a small tolerance keeps the measure stable when a side sits a
    pixel off the ridge.
    """
    ordered = order_quad(quad)
    offsets = np.arange(-tolerance, tolerance + 1e-6, 0.5, dtype=np.float64)
    totals = []
    for index in range(4):
        start = ordered[index].astype(np.float64)
        end = ordered[(index + 1) % 4].astype(np.float64)
        vector = end - start
        length = float(np.hypot(*vector))
        if length < 4.0:
            continue
        unit = vector / length
        normal = np.array([-unit[1], unit[0]])
        parameters = np.linspace(0.05, 0.95, samples)[:, None]
        base = start[None, :] + parameters * vector[None, :]
        positions = base[:, None, :] + offsets[None, :, None] * normal[None, None, :]
        values = _bilinear(magnitude, positions[:, :, 0], positions[:, :, 1])
        totals.append(float(values.max(axis=1).mean()))
    return float(np.mean(totals)) if totals else 0.0


def snap_edges_to_gradient(
    image: np.ndarray,
    quad: np.ndarray,
    radius: float = 12.0,
    samples: int = 48,
    minimum_gain: float = 1.02,
) -> Optional[np.ndarray]:
    """Re-locate each side on the strongest nearby gradient ridge.

    A contour approximation is limited by morphology, noise and the shadow the
    card casts on the surface. Sampling along each side and searching
    perpendicular for the gradient maximum recovers the true boundary, and
    fitting lines to those hits gives sub-pixel corners. The result is only
    kept when the boundary support actually improves, so a quad that is already
    on the ridge is left alone.
    """
    magnitude = _gradient_magnitude(image)
    ordered = order_quad(quad)
    before = _side_support(magnitude, ordered)
    offsets = np.arange(-radius, radius + 0.5, 0.5, dtype=np.float64)
    lines = []

    for index in range(4):
        start = ordered[index].astype(np.float64)
        end = ordered[(index + 1) % 4].astype(np.float64)
        vector = end - start
        length = float(np.hypot(*vector))
        if length < 16.0:
            return None
        unit = vector / length
        normal = np.array([-unit[1], unit[0]])
        parameters = np.linspace(0.04, 0.96, samples)[:, None]
        base = start[None, :] + parameters * vector[None, :]
        positions = base[:, None, :] + offsets[None, :, None] * normal[None, None, :]
        values = _bilinear(magnitude, positions[:, :, 0], positions[:, :, 1])
        best = np.argmax(values, axis=1)
        best_values = values[np.arange(values.shape[0]), best]
        if float(best_values.max()) <= 1.0:
            return None
        interior = (best > 0) & (best < len(offsets) - 1)
        strong = best_values >= 0.35 * float(np.percentile(best_values, 90))
        keep = interior & strong
        if keep.sum() < 8:
            return None
        hits = positions[np.arange(positions.shape[0]), best][keep]
        fitted = _fit_line_robust(hits)
        if fitted is None:
            return None
        lines.append(fitted)

    corners = []
    for index in range(4):
        corner = _line_intersection(lines[(index - 1) % 4], lines[index])
        if corner is None:
            return None
        corners.append(corner)
    refined_quad = order_quad(np.asarray(corners, dtype=np.float32))

    if not is_convex(refined_quad):
        return None
    if np.max(np.linalg.norm(refined_quad - ordered, axis=1)) > 2.0 * radius:
        return None
    ratio = polygon_area(refined_quad) / max(polygon_area(ordered), 1e-6)
    if not 0.7 <= ratio <= 1.3:
        return None
    if _side_support(magnitude, refined_quad) < minimum_gain * before:
        return None
    return refined_quad


def detect_tag_corners(
    image: np.ndarray,
    max_dim: int = 1000,
    min_area_ratio: float = 0.04,
    max_area_ratio: float = 0.95,
    aspect_range: Tuple[float, float] = DEFAULT_ASPECT_RANGE,
    min_fill_ratio: float = 0.72,
    max_fill_ratio: float = 1.02,
    min_contrast: float = MIN_CONTRAST,
    min_boundary_support: float = 0.35,
    refine: bool = True,
) -> DetectionResult:
    """Find the most plausible tag quadrilateral.

    Candidates come from the edge and threshold maps and from the complement of
    the border-connected surface. Each is filtered on area, convexity, aspect
    ratio, fill ratio, contrast against its surroundings and boundary strength,
    then ranked by a
    score that rewards large, well-filled, high-contrast quads with nearly
    equal opposite sides and a busy interior. The winner is refined onto the
    local gradient ridges.
    """
    if image is None or image.size == 0:
        raise DetectionError("Cannot detect a tag in an empty image.")
    if image.ndim == 2:
        work_colour = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        work_colour = image

    height, width = work_colour.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(height, width)))
    if scale < 1.0:
        small = cv2.resize(
            work_colour,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = work_colour.copy()

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    image_area = float(gray.shape[0] * gray.shape[1])
    detail_edges = _adaptive_edges(gray)
    magnitude = _gradient_magnitude(small)
    gradient_scale = max(float(np.percentile(magnitude, 99)), 1.0)

    pool: List[Tuple[str, np.ndarray]] = []
    for map_name, binary in _binary_maps(small):
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:40]:
            pool.append((map_name, contour))
    for contour in _flood_candidates(small):
        pool.append(("surface-region", contour))

    best: Optional[DetectionResult] = None
    for map_name, contour in pool:
        area = float(cv2.contourArea(contour))
        area_ratio = area / image_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        quad = _quad_from_contour(contour)
        if quad is None:
            continue
        quad = orient_landscape(quad)
        if not is_convex(quad):
            continue
        aspect = quad_aspect(quad)
        if not aspect_range[0] <= aspect <= aspect_range[1]:
            continue
        fill_ratio = area / max(polygon_area(quad), 1e-6)
        # A convex card contour never has more area than its quadrilateral;
        # values above 1 mean the contour wrapped around something (for example
        # the surface outside the card) and is not a card.
        if fill_ratio < min_fill_ratio or fill_ratio > max_fill_ratio:
            continue
        contrast = _contrast_between(gray, quad)
        if contrast < min_contrast:
            continue
        # A real card boundary is a strong step on all four sides. Regions that
        # leaked out of a failed segmentation have boundaries running through
        # the surface, where the gradient is an order of magnitude weaker.
        support = _side_support(magnitude, quad)
        if support < min_boundary_support * gradient_scale:
            continue
        shape_score = rectangularity(quad)
        # A leaked region keeps a strong card edge on one side and runs
        # diagonally through the surface on the others, which shows up as
        # opposite sides of very different length.
        if map_name == "surface-region" and shape_score < 0.82:
            continue
        detail = _interior_detail(detail_edges, quad)
        score = (
            area_ratio
            * min(fill_ratio, 1.0)
            * shape_score
            * (0.35 + contrast)
            * (0.35 + detail)
            * _border_penalty(quad, gray.shape[:2])
        )
        if best is not None and score <= best.score:
            continue
        best = DetectionResult(
            quad=quad,
            method=map_name,
            score=float(score),
            area_ratio=float(area_ratio),
            fill_ratio=float(fill_ratio),
            contrast=float(contrast),
            detail=float(detail),
        )

    if best is None:
        raise DetectionError(
            "No four-corner tag candidate passed the area, aspect, fill and contrast checks."
        )

    best.quad = (best.quad / scale).astype(np.float32)
    if refine:
        snapped = snap_edges_to_gradient(
            work_colour, best.quad, radius=max(8.0, 12.0 / max(scale, 1e-6))
        )
        if snapped is not None:
            best.quad = orient_landscape(snapped)
            best.refined = True
    return best


def detection_overlay(image: np.ndarray, quad: Iterable[Sequence[float]]) -> np.ndarray:
    """Draw a detected quadrilateral for debugging and result figures."""
    canvas = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    points = np.round(as_quad(quad)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [points], True, (0, 220, 0), 2, cv2.LINE_AA)
    for index, point in enumerate(points.reshape(-1, 2)):
        cv2.circle(canvas, (int(point[0]), int(point[1])), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(index),
            (int(point[0]) + 7, int(point[1]) - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas

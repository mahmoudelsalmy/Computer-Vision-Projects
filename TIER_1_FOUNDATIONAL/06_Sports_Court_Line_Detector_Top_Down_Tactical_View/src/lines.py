"""Painted-line extraction: line mask, Hough segments, and segment merging.

The pipeline is deliberately classical. Court paint is bright and thin against
a darker, fairly uniform surface, so a morphological white top-hat isolates it
whatever the absolute brightness of the surface or the exposure of the frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

#: A segment must be at least this long to vote for a line.
MIN_SEGMENT_LENGTH_PX = 15.0
#: Upper bound on the share of a frame that may be classified as painted line.
MAX_MASK_FRACTION = 0.20
#: Total length of merged segments before a line is considered for geometry.
MIN_LINE_SUPPORT_PX = 70.0
#: Lines closer than this angle are treated as the same line.
ANGLE_TOLERANCE_DEG = 2.5
#: Lines closer than this distance are treated as the same line.
OFFSET_TOLERANCE_PX = 8.0


@dataclass
class Line:
    """An infinite line in normal form: ``x*cos(theta) + y*sin(theta) = rho``."""

    theta: float          # radians in [0, pi)
    rho: float            # pixels
    support: float        # total length of the merged segments, pixels
    segments: list[tuple[float, float, float, float]] = field(default_factory=list)

    @property
    def direction(self) -> np.ndarray:
        return np.array([-np.sin(self.theta), np.cos(self.theta)], dtype=np.float64)

    def point_at(self, x: float) -> np.ndarray:
        """A point on the line at abscissa ``x``."""
        return np.array([x, (self.rho - x * np.cos(self.theta)) / np.sin(self.theta)], dtype=np.float64)

    def distance_to(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return np.abs(pts[:, 0] * np.cos(self.theta) + pts[:, 1] * np.sin(self.theta) - self.rho)

    def intersect(self, other: "Line") -> np.ndarray | None:
        """Intersection point with ``other``, or ``None`` when near-parallel."""
        a = np.array([[np.cos(self.theta), np.sin(self.theta)],
                      [np.cos(other.theta), np.sin(other.theta)]], dtype=np.float64)
        b = np.array([self.rho, other.rho], dtype=np.float64)
        if abs(np.linalg.det(a)) < 1e-6:
            return None
        return np.linalg.solve(a, b)


def line_from_points(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Return ``(theta, rho)`` for the line through two points."""
    p0 = np.asarray(first, dtype=np.float64)
    p1 = np.asarray(second, dtype=np.float64)
    delta = p1 - p0
    if np.hypot(*delta) < 1e-9:
        raise ValueError("degenerate segment")
    theta = (np.arctan2(delta[1], delta[0]) + np.pi / 2.0) % np.pi
    rho = p0[0] * np.cos(theta) + p0[1] * np.sin(theta)
    return float(theta), float(rho)


def build_line_mask(image: np.ndarray,
                    kernel_size: int = 15,
                    relative_threshold: float = 0.30) -> np.ndarray:
    """Binary mask of bright thin structures (the painted lines).

    Two cues are combined. A white top-hat with a kernel wider than a line keeps
    thin bright structures and suppresses broad bright areas; it is computed on
    the luminance and on the per-pixel minimum colour channel, which is high for
    white paint and low for a coloured surface, so a line that barely changes
    luminance on a green court still changes that channel.

    The response is then divided by the local background brightness before
    thresholding. A global or Otsu threshold drops the far baseline simply
    because it is dimmer than the near ones, while a relative threshold only
    asks that a line be brighter than its own surroundings.
    """
    if image is None or image.size == 0:
        raise ValueError("empty image")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Deliberately no median filter: a line at the far end of the court is one
    # or two pixels wide and a 3x3 median removes exactly that.
    whiteness = gray if image.ndim == 2 else image.min(axis=2)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    response = np.maximum(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel),
                          cv2.morphologyEx(whiteness, cv2.MORPH_TOPHAT, kernel))

    background = cv2.blur(gray, (31, 31)).astype(np.float32)
    relative = response.astype(np.float32) / (background + 8.0)

    # A frame with no structure at all - sensor noise, a blank wall - has a large
    # response almost everywhere, and a fixed threshold would call the whole
    # frame a line. Cap the mask at a plausible share of the frame by raising the
    # threshold to the matching quantile when the fixed one is too permissive.
    quantile = float(np.quantile(relative.reshape(-1), 1.0 - MAX_MASK_FRACTION))
    threshold = max(float(relative_threshold), quantile)
    mask = ((relative > threshold) * 255).astype(np.uint8)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def extract_segments(mask: np.ndarray,
                     hough_threshold: int = 30,
                     min_length: float = MIN_SEGMENT_LENGTH_PX,
                     max_gap: float = 20.0) -> np.ndarray:
    """Probabilistic Hough transform on a line mask. Returns an ``(N, 4)`` array."""
    if mask is None or not mask.any():
        return np.empty((0, 4), dtype=np.float64)
    segments = cv2.HoughLinesP(mask, 1, np.pi / 360.0, hough_threshold,
                               minLineLength=min_length, maxLineGap=max_gap)
    if segments is None:
        return np.empty((0, 4), dtype=np.float64)
    return segments.reshape(-1, 4).astype(np.float64)


def merge_segments(segments: np.ndarray,
                   angle_tolerance_deg: float = ANGLE_TOLERANCE_DEG,
                   offset_tolerance: float = OFFSET_TOLERANCE_PX,
                   min_support: float = MIN_LINE_SUPPORT_PX) -> list[Line]:
    """Group collinear Hough segments into fitted infinite lines.

    Segments are visited longest first and joined to the nearest line whose
    direction and perpendicular distance both fall inside the tolerances. Each
    line is then refitted through every endpoint of its members by total least
    squares.

    The perpendicular distance matters: two segments of one long line can have
    ``rho`` values tens of pixels apart when their angles differ by a couple of
    degrees, so comparing ``rho`` directly would split a single sideline into
    several fragments. The distance from a point on one line to the other does
    not have that problem.
    """
    if segments.size == 0:
        return []

    lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    order = np.argsort(-lengths)

    angle_tolerance = np.deg2rad(angle_tolerance_deg)
    clusters: list[dict] = []
    for index in order:
        x1, y1, x2, y2 = segments[index]
        length = float(lengths[index])
        if length < 1.0:
            continue
        theta, rho = line_from_points((x1, y1), (x2, y2))

        best = None
        best_cost = np.inf
        for cluster in clusters:
            d_theta = _angle_difference(theta, cluster["theta"])
            if d_theta > angle_tolerance:
                continue
            d_offset = _perpendicular_offset(theta, rho, cluster["theta"], cluster["rho"])
            if d_offset > offset_tolerance:
                continue
            cost = d_theta / angle_tolerance + d_offset / offset_tolerance
            if cost < best_cost:
                best, best_cost = cluster, cost

        if best is None:
            best = {"points": [], "weight": 0.0, "segments": [],
                    "theta": theta, "rho": rho}
            clusters.append(best)
        best["points"].extend([(x1, y1), (x2, y2)])
        best["weight"] += length
        best["segments"].append((float(x1), float(y1), float(x2), float(y2)))
        best["theta"], best["rho"] = _fit_line(best["points"])

    lines = [
        Line(theta=cluster["theta"], rho=cluster["rho"], support=cluster["weight"],
             segments=cluster["segments"])
        for cluster in clusters if cluster["weight"] >= min_support
    ]
    lines.sort(key=lambda line: -line.support)
    return lines


def _fit_line(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Total-least-squares line through the given points, as ``(theta, rho)``."""
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - centroid, full_matrices=False)
    direction = vh[0]
    theta = (np.arctan2(direction[1], direction[0]) + np.pi / 2.0) % np.pi
    rho = float(centroid[0] * np.cos(theta) + centroid[1] * np.sin(theta))
    return float(theta), rho


def _perpendicular_offset(theta: float, rho: float,
                          reference_theta: float, reference_rho: float) -> float:
    """Distance from the point of ``(theta, rho)`` nearest the origin to the other line."""
    point = np.array([rho * np.cos(theta), rho * np.sin(theta)])
    return float(abs(point[0] * np.cos(reference_theta) + point[1] * np.sin(reference_theta)
                     - reference_rho))


def _angle_difference(first: float, second: float) -> float:
    delta = (first - second) % np.pi
    return min(delta, np.pi - delta)



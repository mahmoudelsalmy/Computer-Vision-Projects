"""Circle detection on overhead coin images.

The algorithm is the one the baseline used: convert to grey, median blur, then a
gradient Hough transform. It is kept unchanged so that measured results describe
this specific pipeline; only the packaging and validation around it are new.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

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

    # Selected on the training split by scripts/tune_params.py; matches the
    # operating point recorded in docs/results/metrics_public.json.
    blur_ksize: int = 5
    dp: float = 1.5
    min_dist: float = 110.0
    param1: float = 100.0
    param2: float = 35.0
    min_radius: int = 35
    max_radius: int = 110
    refine_subpixel: bool = True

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

# Sub-pixel circle refinement. The Hough accumulator returns an integer radius,
# which biases the measured diameter and quantises it to 2 px. Each detected
# circle is therefore re-fitted to the image gradient along its circumference.
REFINE_BAND_PX = 3.0
REFINE_MIN_INLIERS = 0.45
REFINE_MAX_RADIUS_DELTA_PX = 4.0
REFINE_MAX_CENTER_SHIFT_PX = 2.5
# A coin seen at an angle projects to an ellipse whose major axis still equals the
# physical diameter. Below this axis ratio the major axis is measured instead of
# the circle radius, which would otherwise report the foreshortened minor axis.
FORESHORTEN_RATIO = 0.90
# The boundary points must cover most of the circumference before their second
# moments mean anything: an arc looks elongated to a covariance fit even when it
# lies on a perfect circle.
FORESHORTEN_MIN_ANGULAR_COVERAGE = 0.75


@dataclass(frozen=True)
class Circle:
    """A detected circle in pixel coordinates.

    ``radius`` is the integer radius the Hough accumulator reports, kept because
    it is what the overlay draws and what the baseline measured. ``refined_radius``
    holds the sub-pixel radius from the least-squares edge fit when that fit
    succeeded, and ``diameter_px`` prefers it: an integer radius quantises the
    diameter to 2 px, which at a typical 0.2 mm/px is 0.4 mm of error on coins
    whose denominations are only 1-2 mm apart.
    """

    x: int
    y: int
    radius: int
    refined_radius: Optional[float] = None
    fit_residual_px: Optional[float] = None
    axis_ratio: Optional[float] = None

    @property
    def effective_radius(self) -> float:
        """Radius used for measurement: the sub-pixel fit when available."""
        return float(self.radius) if self.refined_radius is None else float(self.refined_radius)

    @property
    def diameter_px(self) -> float:
        return 2.0 * self.effective_radius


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
    if params.refine_subpixel:
        circles = refine_circles(image, circles, params)
    return circles


def _fit_circle_algebraic(points: np.ndarray) -> Optional[tuple]:
    """Return ``(cx, cy, r)`` from a least-squares circle fit, or None if degenerate."""
    if points.shape[0] < 3:
        return None
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    matrix = np.column_stack([x, y, np.ones_like(x)])
    rhs = -(x * x + y * y)
    try:
        solution, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(solution)):
        return None
    a, b, c = solution
    centre_x = -a / 2.0
    centre_y = -b / 2.0
    squared = centre_x * centre_x + centre_y * centre_y - c
    if not np.isfinite(squared) or squared <= 0:
        return None
    return float(centre_x), float(centre_y), float(np.sqrt(squared))


def refine_circle(
    circle: Circle,
    edge_points: np.ndarray,
    gray: Optional[np.ndarray] = None,
    band_px: float = REFINE_BAND_PX,
) -> Circle:
    """Refit one circle to the edge points within ``band_px`` of its circumference.

    The fit is algebraic (Kåsa) least squares on the candidate points, trimmed
    once: points further than 1.5 px from the first fitted circle are dropped and
    the fit is repeated. The refined radius is kept only when enough of the
    circumference is supported by inliers, the radius moves less than
    ``REFINE_MAX_RADIUS_DELTA_PX`` and the centre moves less than
    ``REFINE_MAX_CENTER_SHIFT_PX``; otherwise the Hough radius is returned
    unchanged, so a bad fit cannot corrupt a good detection.
    """
    if edge_points.shape[0] == 0:
        return circle
    offsets = edge_points - np.array([circle.x, circle.y], dtype=np.float64)
    distances = np.hypot(offsets[:, 0], offsets[:, 1])
    in_band = np.abs(distances - circle.radius) <= band_px
    points = edge_points[in_band]
    if points.shape[0] < 12:
        return circle

    fitted = _fit_circle_algebraic(points)
    if fitted is None:
        return circle
    centre_x, centre_y, radius = fitted

    residuals = np.abs(np.hypot(points[:, 0] - centre_x, points[:, 1] - centre_y) - radius)
    keep = residuals <= 1.5
    if keep.sum() >= 12:
        trimmed = _fit_circle_algebraic(points[keep])
        if trimmed is not None:
            centre_x, centre_y, radius = trimmed
            points = points[keep]
            residuals = np.abs(np.hypot(points[:, 0] - centre_x, points[:, 1] - centre_y) - radius)

    inliers = int((residuals <= 1.5).sum())
    coverage = inliers / max(1.0, 2.0 * np.pi * max(radius, 1.0) / 2.0)
    if coverage < REFINE_MIN_INLIERS:
        return circle
    if abs(radius - circle.radius) > REFINE_MAX_RADIUS_DELTA_PX:
        return circle
    if np.hypot(centre_x - circle.x, centre_y - circle.y) > REFINE_MAX_CENTER_SHIFT_PX:
        return circle
    if not np.isfinite(radius) or radius <= 1.0:
        return circle

    measured_radius = float(radius)
    axis_ratio: Optional[float] = None
    ellipse = None if gray is None else _ellipse_diameter(gray, circle)
    if ellipse is not None:
        major_diameter, ratio = ellipse
        axis_ratio = float(ratio)
        # Only switch to the major axis when the coin is clearly foreshortened and
        # the ellipse agrees with the circle fit on scale.
        if (axis_ratio < FORESHORTEN_RATIO
                and abs(major_diameter - 2.0 * radius) <= 0.25 * 2.0 * radius):
            measured_radius = 0.5 * major_diameter

    return Circle(
        x=int(round(centre_x)),
        y=int(round(centre_y)),
        radius=circle.radius,
        refined_radius=measured_radius,
        fit_residual_px=float(residuals[residuals <= 1.5].mean()) if inliers else None,
        axis_ratio=None if axis_ratio is None else float(axis_ratio),
    )


def angular_coverage(points: np.ndarray, centre: np.ndarray, bins: int = 12) -> float:
    """Return the fraction of angular bins around ``centre`` that contain a point."""
    if points.shape[0] == 0:
        return 0.0
    angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    histogram, _ = np.histogram(angles, bins=bins, range=(-np.pi, np.pi))
    return float((histogram > 0).sum()) / float(bins)


def boundary_axes(points: np.ndarray) -> Optional[tuple]:
    """Return ``(semi_major, semi_minor)`` of the ellipse through boundary points.

    The points are treated as a uniform sample of the coin outline, so the
    covariance eigenvalues of an ellipse with semi-axes ``a`` and ``b`` are
    ``a^2 / 2`` and ``b^2 / 2``. This recovers the axes without ordering the
    points or fitting a parametric ellipse, which makes it robust to gaps in the
    outline where a coin touches a neighbour or the frame.
    """
    if points.shape[0] < 12:
        return None
    centred = points - points.mean(axis=0)
    covariance = np.cov(centred.T)
    if not np.all(np.isfinite(covariance)):
        return None
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
    if eigenvalues[0] <= 0:
        return None
    semi_major = float(np.sqrt(2.0 * eigenvalues[0]))
    semi_minor = float(np.sqrt(2.0 * max(eigenvalues[1], 0.0)))
    if not np.isfinite(semi_major) or not np.isfinite(semi_minor):
        return None
    return semi_major, semi_minor


def _ellipse_diameter(gray: np.ndarray, circle: Circle) -> Optional[tuple]:
    """Return ``(major_diameter_px, axis_ratio)`` of the coin around ``circle``.

    A tilted coin projects to an ellipse whose minor axis is shortened, so a
    circle radius under-reports its diameter. The coin region is segmented in a
    local window with Otsu, the contour nearest the detected centre is fitted
    with an ellipse, and the major axis is returned. The contour must have an
    area consistent with the detected circle and a centre near it, so a
    neighbouring coin or a background region cannot supply the answer.
    """
    height, width = gray.shape[:2]
    radius = float(circle.radius)
    margin = int(round(0.6 * radius)) + 4
    left = max(0, int(round(circle.x - radius)) - margin)
    right = min(width, int(round(circle.x + radius)) + margin)
    top = max(0, int(round(circle.y - radius)) - margin)
    bottom = min(height, int(round(circle.y + radius)) + margin)
    if right - left < 8 or bottom - top < 8:
        return None
    patch = gray[top:bottom, left:right]
    smoothed = cv2.GaussianBlur(patch, (5, 5), 0)
    _, binary = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    expected_area = np.pi * radius * radius
    local_centre = np.array([circle.x - left, circle.y - top], dtype=np.float64)
    best = None
    for candidate in (binary, cv2.bitwise_not(binary)):
        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if contour.shape[0] < 5:
                continue
            area = cv2.contourArea(contour)
            if not 0.55 * expected_area <= area <= 1.45 * expected_area:
                continue
            (centre_x, centre_y), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
            if np.hypot(centre_x - local_centre[0], centre_y - local_centre[1]) > 0.25 * radius:
                continue
            major = float(max(axis_a, axis_b))
            minor = float(min(axis_a, axis_b))
            if major <= 0 or not np.isfinite(major) or not np.isfinite(minor):
                continue
            score = abs(major - 2.0 * radius)
            if best is None or score < best[0]:
                best = (score, major, minor / major)
    if best is None:
        return None
    return best[1], best[2]


def _gradient_edge_points(gray: np.ndarray) -> np.ndarray:
    """Return (x, y) coordinates of strong gradient pixels as a float array."""
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0)
    magnitude = cv2.magnitude(
        cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3),
    )
    if not np.isfinite(magnitude).all():
        return np.empty((0, 2), dtype=np.float64)
    # A percentile alone collapses to zero on a clean synthetic image, where most
    # pixels have no gradient at all; the fraction of the maximum keeps the coin
    # boundary available there without lowering the bar on a noisy photograph.
    threshold = max(float(np.percentile(magnitude, 92.0)), 0.1 * float(magnitude.max()))
    if threshold <= 0:
        return np.empty((0, 2), dtype=np.float64)
    rows, columns = np.nonzero(magnitude >= threshold)
    if rows.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.column_stack([columns, rows]).astype(np.float64)


def refine_circles(
    image: np.ndarray,
    circles: Sequence[Circle],
    params: DetectionParams = DEFAULT_PARAMS,
) -> List[Circle]:
    """Return the circles with sub-pixel radii where the edge fit is well supported."""
    if not circles:
        return list(circles)
    gray = preprocess(image, params)
    edge_points = _gradient_edge_points(gray)
    if edge_points.shape[0] == 0:
        return list(circles)
    return [refine_circle(circle, edge_points, gray) for circle in circles]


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

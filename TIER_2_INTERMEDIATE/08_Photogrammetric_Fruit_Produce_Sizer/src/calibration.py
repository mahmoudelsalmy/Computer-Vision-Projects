"""Plane calibration for metric measurement from a single image.

A reference marker of known side length, lying on the same plane as the produce,
defines the mapping between that plane and the image. The mapping is a
homography, so it stays exact for any point on the plane even when the camera
axis is not perpendicular to it. A single scalar scale in millimetres per pixel
is a special case that is only valid for a fronto-parallel view; this module
uses the full homography and exposes the scalar scale only as a diagnostic and
as a manual fallback.

Two marker types are supported:

``aruco``
    A printed ArUco marker from ``cv2.aruco`` (default dictionary
    ``DICT_4X4_50``, id 0). The known side length is the side of the printed
    black square, which is what the detector returns as the four corners.

``square``
    A plain black square printed on white paper, with no identifier. Detected as
    the largest dark, low-saturation, four-corner convex region. Use it when an
    ArUco marker cannot be printed, at the cost of robustness: any dark square
    object in the scene can be mistaken for the marker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_ARUCO_DICTIONARY = "DICT_4X4_50"
DEFAULT_MARKER_ID = 0
DEFAULT_MARKER_SIDE_MM = 50.0


class CalibrationError(RuntimeError):
    """Raised when the reference marker cannot be found or is unusable."""


@dataclass
class Calibration:
    """Metric calibration of one plane in one image.

    Attributes
    ----------
    homography:
        3x3 matrix mapping plane coordinates in millimetres to image pixels.
    corners_px:
        The four detected marker corners, in the marker's own frame order
        (top-left, top-right, bottom-right, bottom-left as printed).
    mm_per_px:
        Local scale at the marker centre, in millimetres per pixel. Reported for
        diagnostics and for the scalar fallback; measurement uses the
        homography.
    tilt_deg:
        Estimated angle between the plane and the image plane. Zero means the
        camera is perpendicular to the plane. See ``estimate_tilt_deg``.
    """

    marker_type: str
    marker_side_mm: float
    corners_px: np.ndarray
    homography: np.ndarray
    mm_per_px: float
    tilt_deg: float
    marker_id: Optional[int] = None
    marker_area_fraction: float = 0.0

    # -- conversions -----------------------------------------------------
    @property
    def homography_inverse(self) -> np.ndarray:
        return np.linalg.inv(self.homography)

    def image_to_plane(self, points_px: np.ndarray) -> np.ndarray:
        """Map image pixels to plane coordinates in millimetres."""
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.homography_inverse).reshape(-1, 2)

    def plane_to_image(self, points_mm: np.ndarray) -> np.ndarray:
        """Map plane coordinates in millimetres to image pixels."""
        pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.homography).reshape(-1, 2)

    # -- rectification ---------------------------------------------------
    def rectification(
        self,
        image_shape: Sequence[int],
        px_per_mm: float = 6.0,
        max_output_px: int = 4000,
    ) -> Tuple[np.ndarray, Tuple[int, int], Tuple[float, float], float]:
        """Build a transform from a metric rectified image to the input image.

        Returns ``(matrix, (width, height), (origin_x_mm, origin_y_mm),
        effective_px_per_mm)``. A pixel ``(u, v)`` in the rectified image
        corresponds to the plane point
        ``(origin_x_mm + u / px_per_mm, origin_y_mm + v / px_per_mm)``.

        The rectified image covers the whole plane region visible in the input
        image. At a steep tilt that region is a long trapezoid and the requested
        pixel density would produce an enormous image, so the density is reduced
        until the longer side fits ``max_output_px``. The reduction keeps the
        rectified image metric; the effective density is returned so callers
        measure with the value that was actually used.
        """
        if px_per_mm <= 0:
            raise ValueError("px_per_mm must be positive")
        height, width = int(image_shape[0]), int(image_shape[1])
        border = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float64,
        )
        border_mm = self.image_to_plane(border)
        x_min, y_min = border_mm.min(axis=0)
        x_max, y_max = border_mm.max(axis=0)
        extent = max(x_max - x_min, y_max - y_min)
        if extent <= 0:
            raise CalibrationError("degenerate visible plane region")
        if max_output_px and extent * px_per_mm > float(max_output_px):
            px_per_mm = float(max_output_px) / extent
        out_w = int(round((x_max - x_min) * px_per_mm)) + 1
        out_h = int(round((y_max - y_min) * px_per_mm)) + 1
        # rectified pixel (u, v) -> plane millimetres -> input pixels
        scale = np.array(
            [
                [1.0 / px_per_mm, 0.0, x_min],
                [0.0, 1.0 / px_per_mm, y_min],
                [0.0, 0.0, 1.0],
            ]
        )
        return self.homography @ scale, (out_w, out_h), (x_min, y_min), px_per_mm

    def rectify(
        self,
        image: np.ndarray,
        px_per_mm: float = 6.0,
        max_output_px: int = 4000,
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], Tuple[float, float], float]:
        """Warp ``image`` onto a metric top-down view of the plane.

        Returns ``(rectified, matrix, size, origin_mm, effective_px_per_mm)``
        where ``matrix`` maps rectified pixels to input-image pixels.
        """
        matrix, size, origin, effective = self.rectification(
            image.shape, px_per_mm, max_output_px
        )
        # ``matrix`` maps rectified pixels to input pixels, which is what
        # annotations need; warping goes the other way.
        rectified = cv2.warpPerspective(
            image, np.linalg.inv(matrix), size, flags=cv2.INTER_LINEAR,
            borderValue=(0, 0, 0),
        )
        return rectified, matrix, size, origin, effective

    def as_dict(self) -> dict:
        return {
            "marker_type": self.marker_type,
            "marker_id": self.marker_id,
            "marker_side_mm": round(float(self.marker_side_mm), 4),
            "mm_per_px": round(float(self.mm_per_px), 6),
            "tilt_deg": round(float(self.tilt_deg), 3),
            "marker_area_fraction": round(float(self.marker_area_fraction), 6),
            "corners_px": [[round(float(x), 3), round(float(y), 3)] for x, y in self.corners_px],
        }


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def _local_jacobian(homography: np.ndarray, x: float, y: float) -> np.ndarray:
    """Jacobian of the plane-to-image map at plane point ``(x, y)``."""
    h = homography
    w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    if abs(w) < 1e-12:
        raise CalibrationError("degenerate homography")
    u = (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / w
    v = (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / w
    du = np.array([h[0, 0] - u * h[2, 0], h[0, 1] - u * h[2, 1]]) / w
    dv = np.array([h[1, 0] - v * h[2, 0], h[1, 1] - v * h[2, 1]]) / w
    return np.vstack([du, dv])


def estimate_tilt_deg(homography: np.ndarray, side_mm: float) -> float:
    """Estimate the angle between the plane and the image plane, in degrees.

    The affine part of the homography at the marker centre compresses the plane
    by ``cos(tilt)`` along the axis of steepest slope. The ratio of the
    singular values of the local Jacobian therefore gives the tilt directly.
    The relation is exact under orthographic projection and a close
    approximation for the moderate fields of view of a phone camera at typical
    working distance; it is reported as a diagnostic and does not enter the
    measurement, which uses the full homography.
    """
    centre = side_mm / 2.0
    jacobian = _local_jacobian(homography, centre, centre)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    if singular[0] <= 0:
        raise CalibrationError("degenerate homography")
    ratio = float(np.clip(singular[1] / singular[0], 0.0, 1.0))
    return float(np.degrees(np.arccos(ratio)))


def order_quad_clockwise(quad: np.ndarray) -> np.ndarray:
    """Return four points ordered clockwise, starting near the top-left."""
    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def _marker_object_points(side_mm: float) -> np.ndarray:
    return np.array(
        [[0.0, 0.0], [side_mm, 0.0], [side_mm, side_mm], [0.0, side_mm]],
        dtype=np.float32,
    )


def build_calibration(
    corners_px: np.ndarray,
    side_mm: float,
    image_shape: Sequence[int],
    marker_type: str = "aruco",
    marker_id: Optional[int] = None,
) -> Calibration:
    """Fit the plane homography from four marker corners of known side length."""
    corners = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    if not np.all(np.isfinite(corners)):
        raise CalibrationError("marker corners are not finite")
    if side_mm <= 0:
        raise CalibrationError("marker side length must be positive")
    object_points = _marker_object_points(side_mm)
    homography = cv2.getPerspectiveTransform(object_points, corners)
    if not np.all(np.isfinite(homography)):
        raise CalibrationError("could not fit a plane homography")
    centre = side_mm / 2.0
    jacobian = _local_jacobian(homography, centre, centre)
    area_scale = float(np.sqrt(abs(np.linalg.det(jacobian))))
    if area_scale <= 0:
        raise CalibrationError("degenerate plane homography")
    image_area = float(image_shape[0]) * float(image_shape[1])
    return Calibration(
        marker_type=marker_type,
        marker_id=marker_id,
        marker_side_mm=float(side_mm),
        corners_px=corners,
        homography=homography,
        mm_per_px=1.0 / area_scale,
        tilt_deg=estimate_tilt_deg(homography, side_mm),
        marker_area_fraction=float(cv2.contourArea(corners)) / image_area,
    )


# ---------------------------------------------------------------------------
# marker detection
# ---------------------------------------------------------------------------
def _refine_corners(gray: np.ndarray, corners: np.ndarray, radius: int = 5) -> np.ndarray:
    """Sub-pixel refinement of marker corners; returns the input on failure."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(
        gray,
        np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2),
        (radius, radius),
        (-1, -1),
        criteria,
    )
    refined = refined.reshape(-1, 2)
    if refined.shape != (4, 2) or not np.all(np.isfinite(refined)):
        return np.asarray(corners, dtype=np.float32).reshape(4, 2)
    return refined


def detect_aruco_marker(
    image_bgr: np.ndarray,
    marker_id: int = DEFAULT_MARKER_ID,
    dictionary: str = DEFAULT_ARUCO_DICTIONARY,
    refine: bool = True,
) -> Optional[np.ndarray]:
    """Detect one ArUco marker and return its four corners in pixels."""
    if not hasattr(cv2, "aruco"):
        raise CalibrationError(
            "cv2.aruco is unavailable; install opencv-contrib-python>=4.8"
        )
    aruco = cv2.aruco
    if not hasattr(aruco, "getPredefinedDictionary"):
        raise CalibrationError("installed OpenCV does not expose the ArUco module")
    dictionary_id = getattr(aruco, dictionary, None)
    if dictionary_id is None:
        raise CalibrationError(f"unknown ArUco dictionary: {dictionary}")
    predefined = aruco.getPredefinedDictionary(dictionary_id)
    parameters = aruco.DetectorParameters()
    if refine and hasattr(aruco, "CORNER_REFINE_SUBPIX"):
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector = aruco.ArucoDetector(predefined, parameters)
    corners, ids, _ = detector.detectMarkers(image_bgr)
    if ids is None or len(ids) == 0:
        return None
    ids = np.asarray(ids).reshape(-1)
    if marker_id not in ids:
        return None
    quad = np.asarray(corners[int(np.where(ids == marker_id)[0][0])]).reshape(4, 2)
    return quad.astype(np.float32)


def detect_square_marker(
    image_bgr: np.ndarray,
    min_area_fraction: float = 2e-4,
    max_area_fraction: float = 0.5,
    min_solidity: float = 0.85,
    max_mean_saturation: float = 70.0,
) -> Optional[np.ndarray]:
    """Detect a plain black square on a light background.

    Candidates are dark, convex, four-corner regions that are at least roughly
    square-shaped and whose interior is neutral (low saturation). The largest
    valid candidate wins. Corners are returned clockwise from the top-left.
    """
    height, width = image_bgr.shape[:2]
    image_area = float(height * width)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, dark = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    best: Optional[Tuple[float, np.ndarray]] = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area_fraction * image_area or area > max_area_fraction * image_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = approx.reshape(4, 2).astype(np.float32)
        if area / max(cv2.contourArea(quad), 1e-6) < min_solidity:
            continue
        ordered = order_quad_clockwise(quad)
        sides = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
        if sides.min() <= 0:
            continue
        if sides.min() / sides.max() < 0.30:
            continue
        interior = np.zeros((height, width), np.uint8)
        cv2.fillPoly(interior, [ordered.astype(np.int32)], 255)
        interior = cv2.erode(interior, np.ones((5, 5), np.uint8))
        if not np.any(interior > 0):
            continue
        mean_saturation = float(hsv[:, :, 1][interior > 0].mean())
        if mean_saturation > max_mean_saturation:
            continue
        if best is None or area > best[0]:
            best = (area, ordered)
    if best is None:
        return None
    return _refine_corners(gray, best[1])


def calibrate_from_image(
    image_bgr: np.ndarray,
    marker: str = "aruco",
    marker_side_mm: float = DEFAULT_MARKER_SIDE_MM,
    marker_id: int = DEFAULT_MARKER_ID,
    dictionary: str = DEFAULT_ARUCO_DICTIONARY,
    refine: bool = True,
) -> Calibration:
    """Detect the reference marker and return a plane calibration."""
    if image_bgr is None or image_bgr.size == 0:
        raise CalibrationError("empty image")
    if marker == "aruco":
        corners = detect_aruco_marker(image_bgr, marker_id=marker_id, dictionary=dictionary)
        if corners is None:
            raise CalibrationError(
                f"ArUco marker id {marker_id} ({dictionary}) not found in the image"
            )
    elif marker == "square":
        corners = detect_square_marker(image_bgr)
        if corners is None:
            raise CalibrationError("no black square reference marker found in the image")
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        corners = _refine_corners(gray, corners) if refine else corners
    else:
        raise CalibrationError(f"unsupported marker type: {marker}")
    return build_calibration(
        corners,
        marker_side_mm,
        image_bgr.shape,
        marker_type=marker,
        marker_id=marker_id if marker == "aruco" else None,
    )


def calibrate_manual(
    corners_px: Sequence[Sequence[float]],
    marker_side_mm: float,
    image_shape: Sequence[int],
) -> Calibration:
    """Build a calibration from reference corners supplied by hand.

    Needed when the marker cannot be detected automatically, for example under
    heavy glare, severe motion blur, or when the reference is partly outside the
    frame. Corner order is the printed order of the marker: top-left, top-right,
    bottom-right, bottom-left.
    """
    corners = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    return build_calibration(
        corners, marker_side_mm, image_shape, marker_type="manual", marker_id=None
    )


def scalar_calibration(
    reference_width_mm: float, reference_pixel_width: float, image_shape: Sequence[int]
) -> Calibration:
    """Legacy scalar calibration from a hand-measured reference in pixels.

    Retained for compatibility with the original script and as a documented
    fallback when no marker is available. It assumes a fronto-parallel view, so
    any camera tilt introduces a scale error that grows roughly with
    ``1 / cos(tilt)`` along the tilt direction.
    """
    if reference_pixel_width <= 0:
        raise CalibrationError("reference pixel width must be positive")
    scale = float(reference_pixel_width) / float(reference_width_mm)
    homography = np.array(
        [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    height, width = int(image_shape[0]), int(image_shape[1])
    return Calibration(
        marker_type="scalar",
        marker_id=None,
        marker_side_mm=float(reference_width_mm),
        corners_px=np.zeros((4, 2), dtype=np.float32),
        homography=homography,
        mm_per_px=1.0 / scale,
        tilt_deg=0.0,
        marker_area_fraction=0.0,
    )

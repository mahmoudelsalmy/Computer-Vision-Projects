"""Regulation tennis court geometry and canonical top-down rendering.

World coordinates are metres on the court plane. ``X`` runs along the length of
the court (0 at one baseline, ``COURT_LENGTH_M`` at the other) and ``Y`` runs
across the width (0 at one doubles sideline, ``COURT_WIDTH_M`` at the other).
The net stands at ``NET_X_M``. The origin is the corner of the doubles court.

Dimensions follow the ITF Rules of Tennis 2023, Rule 1 ("The Court"):

* the court is a rectangle 23.77 m long;
* it is 10.97 m wide for doubles and 8.23 m wide for singles, so each singles
  sideline sits 1.37 m inside its doubles sideline;
* the service lines are 6.40 m from the net and run between the singles
  sidelines;
* the centre service line divides the two service courts;
* all lines are 50 mm wide (the baseline may be up to 100 mm);
* each baseline carries a 100 mm centre mark.

Source: International Tennis Federation, Rules of Tennis 2023, Rule 1.
https://www.itftennis.com/en/about-us/governance/rules-and-regulations/
"""
from __future__ import annotations

import numpy as np
import cv2

COURT_LENGTH_M = 23.77
COURT_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23
SERVICE_LINE_FROM_NET_M = 6.40
LINE_WIDTH_M = 0.05
CENTRE_MARK_LENGTH_M = 0.10

NET_X_M = COURT_LENGTH_M / 2.0
SINGLES_OFFSET_M = (COURT_WIDTH_M - SINGLES_WIDTH_M) / 2.0
SERVICE_LINE_X_M = (NET_X_M - SERVICE_LINE_FROM_NET_M, NET_X_M + SERVICE_LINE_FROM_NET_M)
HALF_WIDTH_M = COURT_WIDTH_M / 2.0

#: Length-to-width ratio of the doubles court. Every top-down canvas uses it.
ASPECT_RATIO = COURT_LENGTH_M / COURT_WIDTH_M

DEFAULT_PIXELS_PER_METRE = 40


def canvas_size(pixels_per_metre: float = DEFAULT_PIXELS_PER_METRE) -> tuple[int, int]:
    """Return ``(width, height)`` in pixels for a top-down canvas.

    The width comes straight from the scale and the height is derived from the
    court's true proportions, so the canvas never distorts the court.
    """
    if pixels_per_metre <= 0:
        raise ValueError("pixels_per_metre must be positive")
    width = max(2, int(round(COURT_LENGTH_M * pixels_per_metre)))
    height = max(2, int(round(width * COURT_WIDTH_M / COURT_LENGTH_M)))
    return width, height


def corner_world_points() -> np.ndarray:
    """The four doubles-court corners in metres, ordered TL, TR, BR, BL.

    "Top" is the low-``Y`` sideline, so the canonical view looks down on the
    court with one baseline on the left and the other on the right.
    """
    return np.float32([
        [0.0, 0.0],
        [COURT_LENGTH_M, 0.0],
        [COURT_LENGTH_M, COURT_WIDTH_M],
        [0.0, COURT_WIDTH_M],
    ])


def canvas_corner_points(pixels_per_metre: float = DEFAULT_PIXELS_PER_METRE) -> np.ndarray:
    """The four corners of the canonical canvas, in pixels, ordered TL, TR, BR, BL."""
    width, height = canvas_size(pixels_per_metre)
    return np.float32([
        [0.0, 0.0],
        [COURT_LENGTH_M * pixels_per_metre, 0.0],
        [COURT_LENGTH_M * pixels_per_metre, COURT_WIDTH_M * pixels_per_metre],
        [0.0, COURT_WIDTH_M * pixels_per_metre],
    ])


def world_to_canvas_matrix(pixels_per_metre: float = DEFAULT_PIXELS_PER_METRE) -> np.ndarray:
    """3x3 matrix mapping world metres to canonical canvas pixels."""
    return np.array([
        [pixels_per_metre, 0.0, 0.0],
        [0.0, pixels_per_metre, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def court_segments(include_centre_marks: bool = True) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Painted line segments of the doubles court, in metres.

    The net is not painted and is therefore not included.
    """
    length = COURT_LENGTH_M
    width = COURT_WIDTH_M
    low = SINGLES_OFFSET_M
    high = COURT_WIDTH_M - SINGLES_OFFSET_M
    service_left, service_right = SERVICE_LINE_X_M

    segments = [
        # Doubles boundary.
        ((0.0, 0.0), (length, 0.0)),
        ((length, 0.0), (length, width)),
        ((length, width), (0.0, width)),
        ((0.0, width), (0.0, 0.0)),
        # Singles sidelines.
        ((0.0, low), (length, low)),
        ((0.0, high), (length, high)),
        # Service lines.
        ((service_left, low), (service_left, high)),
        ((service_right, low), (service_right, high)),
        # Centre service line.
        ((service_left, HALF_WIDTH_M), (service_right, HALF_WIDTH_M)),
    ]
    if include_centre_marks:
        segments.extend([
            ((0.0, HALF_WIDTH_M), (CENTRE_MARK_LENGTH_M, HALF_WIDTH_M)),
            ((length - CENTRE_MARK_LENGTH_M, HALF_WIDTH_M), (length, HALF_WIDTH_M)),
        ])
    return segments


def court_line_mask(
    pixels_per_metre: float = DEFAULT_PIXELS_PER_METRE,
    line_width_m: float = LINE_WIDTH_M,
    margin_px: int = 2,
) -> np.ndarray:
    """Binary mask of the painted court lines on the canonical canvas.

    The mask is padded by ``margin_px`` so that the boundary lines are not
    clipped by the canvas edge; use :func:`model_to_world_matrix` with the same
    margin to map mask pixels back to court metres.
    """
    if margin_px < 0:
        raise ValueError("margin_px must not be negative")
    width, height = canvas_size(pixels_per_metre)
    mask = np.zeros((height + 2 * margin_px, width + 2 * margin_px), dtype=np.uint8)
    thickness = max(1, int(round(line_width_m * pixels_per_metre)))
    for start, end in court_segments():
        p0 = _to_pixels(start, pixels_per_metre)
        p1 = _to_pixels(end, pixels_per_metre)
        cv2.line(mask, (p0[0] + margin_px, p0[1] + margin_px),
                 (p1[0] + margin_px, p1[1] + margin_px), 255, thickness, cv2.LINE_AA)
    return (mask > 127).astype(np.uint8) * 255


def model_to_world_matrix(pixels_per_metre: float = DEFAULT_PIXELS_PER_METRE,
                          margin_px: int = 2) -> np.ndarray:
    """3x3 matrix mapping :func:`court_line_mask` pixels to court metres."""
    return np.array([
        [1.0 / pixels_per_metre, 0.0, -margin_px / pixels_per_metre],
        [0.0, 1.0 / pixels_per_metre, -margin_px / pixels_per_metre],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def render_court_template(
    pixels_per_metre: float = DEFAULT_PIXELS_PER_METRE,
    surface_bgr: tuple[int, int, int] = (74, 112, 74),
    line_bgr: tuple[int, int, int] = (236, 236, 236),
    line_width_m: float = LINE_WIDTH_M,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a clean top-down view of the painted court.

    This is the ground-truth reference image for the synthetic benchmark and the
    backdrop for the overlay drawn on produced top-down views.
    """
    width, height = canvas_size(pixels_per_metre)
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = np.asarray(surface_bgr, dtype=np.uint8)
    if noise_sigma > 0.0:
        rng = rng or np.random.default_rng(0)
        texture = rng.normal(0.0, noise_sigma, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + texture, 0, 255).astype(np.uint8)

    thickness = max(1, int(round(line_width_m * pixels_per_metre)))
    for start, end in court_segments():
        cv2.line(canvas, _to_pixels(start, pixels_per_metre), _to_pixels(end, pixels_per_metre),
                 line_bgr, thickness, cv2.LINE_AA)
    return canvas


def scoring_segments() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The nine painted lines a rectification is scored against.

    The two 100 mm centre marks are left out: they are a few pixels wide in a
    typical frame and their absence says nothing about the rectification.
    """
    return court_segments(include_centre_marks=False)


def labelled_line_mask(pixels_per_metre: float = DEFAULT_PIXELS_PER_METRE,
                       line_width_m: float = LINE_WIDTH_M,
                       margin_px: int = 2) -> np.ndarray:
    """Line mask with one label per painted line, for per-line scoring.

    Pixel value ``k`` marks line ``k`` of :func:`scoring_segments`, counting from
    one, so a warped copy of this mask can be scored line by line.
    """
    if margin_px < 0:
        raise ValueError("margin_px must not be negative")
    width, height = canvas_size(pixels_per_metre)
    mask = np.zeros((height + 2 * margin_px, width + 2 * margin_px), dtype=np.uint8)
    thickness = max(1, int(round(line_width_m * pixels_per_metre)))
    for index, (start, end) in enumerate(scoring_segments(), start=1):
        p0 = _to_pixels(start, pixels_per_metre)
        p1 = _to_pixels(end, pixels_per_metre)
        # No antialiasing: blending two labels would invent a third.
        cv2.line(mask, (p0[0] + margin_px, p0[1] + margin_px),
                 (p1[0] + margin_px, p1[1] + margin_px), index, thickness, cv2.LINE_8)
    return mask


def _to_pixels(point: tuple[float, float], pixels_per_metre: float) -> tuple[int, int]:
    return int(round(point[0] * pixels_per_metre)), int(round(point[1] * pixels_per_metre))

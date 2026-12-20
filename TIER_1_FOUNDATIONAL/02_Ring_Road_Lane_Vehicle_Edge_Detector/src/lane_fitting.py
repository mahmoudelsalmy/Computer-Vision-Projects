"""Lane fitting on top of Hough line segments.

Segments returned by the probabilistic Hough transform are split into a left
and a right group by the sign of their slope, then each group is reduced to a
single straight line with a least-squares fit.
"""

from __future__ import annotations

import cv2
import numpy as np

HOUGH_THRESHOLD = 45
HOUGH_MIN_LINE_LENGTH = 35
HOUGH_MAX_LINE_GAP = 100

LANE_TOP_Y_RATIO = 0.60
LANE_COLOR = (0, 255, 0)
LANE_THICKNESS = 6
MIN_ABS_LANE_SLOPE = 0.3
MAX_ABS_LANE_SLOPE = 10.0


def find_segments(
    roi_edges: np.ndarray,
    threshold: int = HOUGH_THRESHOLD,
    min_line_length: int = HOUGH_MIN_LINE_LENGTH,
    max_line_gap: int = HOUGH_MAX_LINE_GAP,
) -> np.ndarray:
    """Detect line segments in an edge map.

    Returns an ``(N, 4)`` int array of ``x1, y1, x2, y2`` rows. The array is
    empty when no segment is found.
    """
    lines = cv2.HoughLinesP(
        roi_edges,
        1,
        np.pi / 180,
        threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)
    return np.asarray(lines, dtype=np.int32).reshape(-1, 4)


def segment_slope(segment) -> float | None:
    """Slope ``dy/dx`` of a segment, or ``None`` when it is vertical."""
    x1, y1, x2, y2 = (float(v) for v in segment[:4])
    dx = x2 - x1
    if dx == 0:
        return None
    return (y2 - y1) / dx


def classify_segments(segments) -> tuple[list, list]:
    """Split segments into left and right lane groups by slope sign.

    Image coordinates have the origin at the top left, so a left lane marking
    runs up and to the right (negative slope) and a right marking runs up and
    to the left (positive slope). Vertical segments have no usable slope and
    are dropped.
    """
    left: list = []
    right: list = []
    for segment in segments:
        slope = segment_slope(segment)
        if slope is None or not (MIN_ABS_LANE_SLOPE <= abs(slope) <= MAX_ABS_LANE_SLOPE):
            continue
        segment = [int(v) for v in segment[:4]]
        if slope < 0:
            left.append(segment)
        else:
            right.append(segment)
    return left, right


def fit_line(
    segments,
    frame_height: int,
    top_y_ratio: float = LANE_TOP_Y_RATIO,
) -> tuple[int, int, int, int] | None:
    """Fit one straight line to a group of segments.

    Returns ``(x_bottom, y_bottom, x_top, y_top)`` where the line spans from the
    bottom of the frame to ``top_y_ratio * frame_height``, or ``None`` when the
    group is empty or the fit is degenerate.
    """
    if len(segments) == 0:
        return None

    points = np.array(
        [(x, y) for x1, y1, x2, y2 in segments for x, y in ((x1, y1), (x2, y2))],
        dtype=np.float32,
    )
    vx, vy, x0, y0 = (float(v) for v in cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).flatten())
    if abs(vy) < 1e-6:
        return None

    y_bottom = frame_height
    y_top = int(top_y_ratio * frame_height)
    x_bottom = int(round(x0 + (y_bottom - y0) * vx / vy))
    x_top = int(round(x0 + (y_top - y0) * vx / vy))
    return x_bottom, y_bottom, x_top, y_top


def fit_lane_lines(
    segments,
    frame_height: int,
    top_y_ratio: float = LANE_TOP_Y_RATIO,
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    """Classify segments and fit a line to each side.

    Either element is ``None`` when that side was not detected.
    """
    left_segments, right_segments = classify_segments(segments)
    left_line = fit_line(left_segments, frame_height, top_y_ratio)
    right_line = fit_line(right_segments, frame_height, top_y_ratio)
    return left_line, right_line


def draw_line(
    frame: np.ndarray,
    line: tuple[int, int, int, int],
    color: tuple[int, int, int] = LANE_COLOR,
    thickness: int = LANE_THICKNESS,
) -> np.ndarray:
    """Draw one fitted lane line on ``frame`` in place and return it.

    Single-channel frames are drawn in white, because a colour triple would be
    reduced to its first component (zero for the default lane colour) and the
    overlay would be invisible.
    """
    x1, y1, x2, y2 = line
    paint = 255 if frame.ndim == 2 else color
    cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), paint, thickness)
    return frame


def draw_lanes(
    frame: np.ndarray,
    lines,
    color: tuple[int, int, int] = LANE_COLOR,
    thickness: int = LANE_THICKNESS,
) -> np.ndarray:
    """Draw every non-``None`` line in ``lines`` on a copy of ``frame``."""
    overlay = frame.copy()
    for line in lines:
        if line is not None:
            draw_line(overlay, line, color, thickness)
    return overlay

"""Top-down rendering and diagnostic overlays."""
from __future__ import annotations

import cv2
import numpy as np

import court
import geometry


def render_topdown(image: np.ndarray,
                   homography: np.ndarray,
                   pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE) -> np.ndarray:
    """Warp the image onto the canonical canvas at the court's true proportions.

    ``homography`` maps image pixels to the canonical canvas, so the output
    aspect ratio is the court's own 23.77:10.97 whatever the camera did.
    """
    if image is None or image.size == 0:
        raise ValueError("empty image")
    size = court.canvas_size(pixels_per_metre)
    return cv2.warpPerspective(image, homography, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def draw_court_overlay(canvas: np.ndarray,
                       pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE,
                       colour: tuple[int, int, int] = (0, 215, 255),
                       thickness: int = 1) -> np.ndarray:
    """Draw the regulation court model on a top-down canvas, for comparison."""
    out = canvas.copy()
    for start, end in court.court_segments():
        p0 = (int(round(start[0] * pixels_per_metre)), int(round(start[1] * pixels_per_metre)))
        p1 = (int(round(end[0] * pixels_per_metre)), int(round(end[1] * pixels_per_metre)))
        cv2.line(out, p0, p1, colour, thickness, cv2.LINE_AA)
    net_start = (int(round(court.NET_X_M * pixels_per_metre)), 0)
    net_end = (int(round(court.NET_X_M * pixels_per_metre)), out.shape[0] - 1)
    cv2.line(out, net_start, net_end, colour, 1, cv2.LINE_AA)
    return out


def draw_detection(image: np.ndarray,
                   detection,
                   colour: tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Overlay the detected lines, quadrilateral and corner labels on the frame."""
    out = image.copy()
    if detection is None:
        cv2.putText(out, "no court detected", (16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 255), 2, cv2.LINE_AA)
        return out

    for line in getattr(detection, "lines", [])[:24]:
        point = line.point_at(0.0)
        other = line.point_at(float(out.shape[1]))
        if np.all(np.isfinite(point)) and np.all(np.isfinite(other)):
            cv2.line(out, tuple(np.round(point).astype(int)),
                     tuple(np.round(other).astype(int)), (200, 160, 0), 1, cv2.LINE_AA)

    polygon = np.round(detection.corners).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [polygon], True, colour, 2, cv2.LINE_AA)
    labels = ["TL", "TR", "BR", "BL"]
    for point, label in zip(detection.corners, labels):
        centre = tuple(np.round(point).astype(int))
        cv2.circle(out, centre, 5, colour, -1, cv2.LINE_AA)
        cv2.putText(out, label, (centre[0] + 8, centre[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    return out


def draw_points_on_topdown(canvas: np.ndarray,
                           points: np.ndarray,
                           pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE,
                           colour: tuple[int, int, int] = (0, 0, 255),
                           radius: int = 6) -> np.ndarray:
    """Mark court positions (metres) on a top-down canvas."""
    out = canvas.copy()
    for point in np.asarray(points, dtype=np.float64).reshape(-1, 2):
        centre = (int(round(point[0] * pixels_per_metre)),
                  int(round(point[1] * pixels_per_metre)))
        cv2.circle(out, centre, radius, colour, -1, cv2.LINE_AA)
        cv2.circle(out, centre, radius, (255, 255, 255), 1, cv2.LINE_AA)
    return out

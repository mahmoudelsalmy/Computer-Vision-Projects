"""Metric measurement of segmented produce items.

All inputs here are in a metric rectified image: one pixel spans
``1 / px_per_mm`` millimetres and the axes are the axes of the reference plane.
Lengths are therefore reported directly in millimetres with no per-item scale
correction, which is what makes the measurement valid across the whole plane
and at any camera tilt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class ProduceMeasurement:
    """Size of one produce item, in millimetres on the reference plane."""

    index: int
    label: int
    width_mm: float
    height_mm: float
    angle_deg: float
    area_mm2: float
    equivalent_diameter_mm: float
    centroid_mm: Tuple[float, float]
    box_corners_mm: List[Tuple[float, float]]

    def as_dict(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "width_mm": round(self.width_mm, 2),
            "height_mm": round(self.height_mm, 2),
            "angle_deg": round(self.angle_deg, 2),
            "area_mm2": round(self.area_mm2, 1),
            "equivalent_diameter_mm": round(self.equivalent_diameter_mm, 2),
            "centroid_mm": [round(self.centroid_mm[0], 2), round(self.centroid_mm[1], 2)],
            "box_corners_mm": [
                [round(x, 2), round(y, 2)] for x, y in self.box_corners_mm
            ],
        }


def measure_contour(
    contour_px: np.ndarray,
    px_per_mm: float,
    origin_mm: Sequence[float] = (0.0, 0.0),
    index: int = 0,
    label: int = 0,
) -> ProduceMeasurement:
    """Measure one contour given in rectified pixel coordinates."""
    if px_per_mm <= 0:
        raise ValueError("px_per_mm must be positive")
    contour = np.asarray(contour_px, dtype=np.float32).reshape(-1, 1, 2)
    if len(contour) < 3:
        raise ValueError("a contour needs at least three points")
    (centre_x, centre_y), (side_a, side_b), angle = cv2.minAreaRect(contour)
    box = cv2.boxPoints(((centre_x, centre_y), (side_a, side_b), angle))
    to_mm = 1.0 / px_per_mm
    origin_x, origin_y = float(origin_mm[0]), float(origin_mm[1])
    width_mm = max(side_a, side_b) * to_mm
    height_mm = min(side_a, side_b) * to_mm
    area_mm2 = float(cv2.contourArea(contour)) * to_mm * to_mm
    centroid = np.asarray(contour, dtype=np.float64).reshape(-1, 2).mean(axis=0) * to_mm
    return ProduceMeasurement(
        index=index,
        label=label,
        width_mm=float(width_mm),
        height_mm=float(height_mm),
        angle_deg=float(angle),
        area_mm2=area_mm2,
        equivalent_diameter_mm=float(np.sqrt(4.0 * area_mm2 / np.pi)) if area_mm2 > 0 else 0.0,
        centroid_mm=(float(centroid[0]) + origin_x, float(centroid[1]) + origin_y),
        box_corners_mm=[
            (float(x) * to_mm + origin_x, float(y) * to_mm + origin_y) for x, y in box
        ],
    )


def measure_items(
    contours: Sequence[np.ndarray],
    px_per_mm: float,
    origin_mm: Sequence[float] = (0.0, 0.0),
    labels: Sequence[int] | None = None,
) -> List[ProduceMeasurement]:
    """Measure every contour and return the results ordered by area, largest first."""
    measurements: List[ProduceMeasurement] = []
    for position, contour in enumerate(contours):
        label = int(labels[position]) if labels is not None else position
        measurements.append(
            measure_contour(
                contour, px_per_mm, origin_mm=origin_mm, index=position, label=label
            )
        )
    measurements.sort(key=lambda item: item.area_mm2, reverse=True)
    for position, item in enumerate(measurements):
        item.index = position
    return measurements


def draw_annotations(
    image: np.ndarray,
    measurements: Sequence[ProduceMeasurement],
    matrix: np.ndarray,
    px_per_mm: float,
    origin_mm: Sequence[float],
    marker_corners_px: np.ndarray | None = None,
) -> np.ndarray:
    """Draw measurements onto the input image.

    ``matrix`` maps rectified pixels to input-image pixels, so measurement
    geometry defined on the rectified plane can be projected back for display.
    """
    canvas = image.copy()
    if marker_corners_px is not None and np.asarray(marker_corners_px).any():
        polygon = np.asarray(marker_corners_px, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [polygon], True, (0, 200, 0), 2)
    origin_x, origin_y = float(origin_mm[0]), float(origin_mm[1])
    for item in measurements:
        corners_mm = np.array(item.box_corners_mm, dtype=np.float64)
        rectified_px = np.column_stack(
            [
                (corners_mm[:, 0] - origin_x) * px_per_mm,
                (corners_mm[:, 1] - origin_y) * px_per_mm,
            ]
        ).astype(np.float64)
        image_px = cv2.perspectiveTransform(
            rectified_px.reshape(-1, 1, 2), matrix
        ).reshape(-1, 2)
        polygon = np.round(image_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [polygon], True, (0, 140, 255), 2)
        anchor = tuple(np.round(image_px.mean(axis=0)).astype(int))
        label = f"{item.width_mm:.1f} x {item.height_mm:.1f} mm"
        cv2.putText(
            canvas,
            label,
            (anchor[0] - 70, max(anchor[1], 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (anchor[0] - 70, max(anchor[1], 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas

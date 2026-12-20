"""End-to-end analysis: calibrate, rectify, segment, measure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import calibration as calibration_module
from . import measurement as measurement_module
from . import segmentation as segmentation_module


@dataclass
class AnalysisParams:
    colors: Sequence[str] = segmentation_module.DEFAULT_COLORS
    min_area_mm2: float = 150.0
    min_solidity: float = 0.55
    px_per_mm: float = 4.0
    max_output_px: int = 4000
    split_touching: bool = True
    open_radius_mm: float = 1.5
    close_radius_mm: float = 3.0


@dataclass
class AnalysisResult:
    calibration: calibration_module.Calibration
    rectified: np.ndarray
    matrix: np.ndarray
    size: Tuple[int, int]
    origin_mm: Tuple[float, float]
    segmentation: segmentation_module.SegmentationResult
    measurements: List[measurement_module.ProduceMeasurement] = field(default_factory=list)
    px_per_mm: float = 4.0

    def as_dict(self) -> dict:
        return {
            "calibration": self.calibration.as_dict(),
            "rectified_size_px": [int(self.size[0]), int(self.size[1])],
            "px_per_mm": round(float(self.px_per_mm), 3),
            "item_count": len(self.measurements),
            "measurements": [item.as_dict() for item in self.measurements],
        }


def _exclusion_mask_rectified(
    calibration: calibration_module.Calibration,
    size: Tuple[int, int],
    px_per_mm: float,
    origin_mm: Tuple[float, float],
    margin_mm: float = 2.0,
) -> Optional[np.ndarray]:
    corners = np.asarray(calibration.corners_px, dtype=np.float64).reshape(4, 2)
    if not corners.any():
        return None
    corners_mm = calibration.image_to_plane(corners)
    rectified = np.column_stack(
        [
            (corners_mm[:, 0] - origin_mm[0]) * px_per_mm,
            (corners_mm[:, 1] - origin_mm[1]) * px_per_mm,
        ]
    )
    mask = np.zeros((int(size[1]), int(size[0])), np.uint8)
    cv2.fillPoly(mask, [np.round(rectified).astype(np.int32)], 255)
    margin_px = max(1, int(round(margin_mm * px_per_mm)))
    return cv2.dilate(
        mask, np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
    )


def analyze(
    image_bgr: np.ndarray,
    calibration: calibration_module.Calibration,
    params: AnalysisParams | None = None,
) -> AnalysisResult:
    """Run the full measurement pipeline on one image."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("empty image")
    params = params or AnalysisParams()
    rectified, matrix, size, origin_mm, px_per_mm = calibration.rectify(
        image_bgr, px_per_mm=params.px_per_mm, max_output_px=params.max_output_px
    )
    exclude = _exclusion_mask_rectified(calibration, size, px_per_mm, origin_mm)
    segmentation = segmentation_module.segment(
        rectified,
        px_per_mm=px_per_mm,
        colors=params.colors,
        min_area_mm2=params.min_area_mm2,
        min_solidity=params.min_solidity,
        open_radius_mm=params.open_radius_mm,
        close_radius_mm=params.close_radius_mm,
        split_touching=params.split_touching,
        exclude_mask=exclude,
    )
    measurements = measurement_module.measure_items(
        segmentation.contours,
        px_per_mm=px_per_mm,
        origin_mm=origin_mm,
        labels=segmentation.item_labels,
    )
    return AnalysisResult(
        calibration=calibration,
        rectified=rectified,
        matrix=matrix,
        size=size,
        origin_mm=origin_mm,
        segmentation=segmentation,
        measurements=measurements,
        px_per_mm=px_per_mm,
    )


def annotate(
    image_bgr: np.ndarray,
    result: AnalysisResult,
    params: AnalysisParams | None = None,
) -> np.ndarray:
    """Draw the detected marker and measured boxes onto the input image."""
    params = params or AnalysisParams()
    return measurement_module.draw_annotations(
        image_bgr,
        result.measurements,
        matrix=result.matrix,
        px_per_mm=result.px_per_mm,
        origin_mm=result.origin_mm,
        marker_corners_px=result.calibration.corners_px,
    )

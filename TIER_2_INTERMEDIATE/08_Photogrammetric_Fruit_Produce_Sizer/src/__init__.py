"""Photogrammetric produce sizer.

Modules:
    calibration: reference marker detection and plane homography
    segmentation: colour segmentation in metric rectified space
    measurement: millimetre measurements from segmented contours
    pipeline: end-to-end analysis and annotation
    cli: command line interface
"""

from .calibration import Calibration, CalibrationError
from .measurement import ProduceMeasurement
from .pipeline import AnalysisParams, AnalysisResult, analyze

__all__ = [
    "Calibration",
    "CalibrationError",
    "ProduceMeasurement",
    "AnalysisParams",
    "AnalysisResult",
    "analyze",
]

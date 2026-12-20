"""Egyptian coin counter: circle detection, scale calibration and denomination assignment."""

from .assignment import Assignment, assign_denomination
from .calibration import diameter_mm, mm_per_pixel_from_reference
from .config import DEFAULT_TOLERANCE_MM, ConfigError, Denomination, load_denominations
from .counter import CountResult, DetectedCoin, annotate, count_coins
from .detection import Circle, DetectionParams, ImageReadError, detect_circles, read_image

__all__ = [
    "Assignment",
    "Circle",
    "ConfigError",
    "CountResult",
    "DEFAULT_TOLERANCE_MM",
    "Denomination",
    "DetectedCoin",
    "DetectionParams",
    "ImageReadError",
    "annotate",
    "assign_denomination",
    "count_coins",
    "detect_circles",
    "diameter_mm",
    "load_denominations",
    "mm_per_pixel_from_reference",
    "read_image",
]

"""Vehicle detection, tracking, line counting and classification.

The package is split into stages so each one can be tested in isolation:

``detector``    background subtraction and contour filtering (foreground masks).
``tracker``     IoU cost matching that keeps a stable identity per vehicle.
``counter``     virtual-line crossing logic with hysteresis and once-only counting.
``classifier``  hand-crafted features plus a small softmax model for vehicle type.
``pipeline``    wires the stages together and renders the annotated video.
"""

from .classifier import CLASSES, VehicleClassifier, extract_features
from .counter import CrossingEvent, LineCrossingCounter
from .detector import Detection, DetectorConfig, ForegroundDetector
from .tracker import Track, Tracker, TrackerConfig

__all__ = [
    "CLASSES",
    "CrossingEvent",
    "Detection",
    "DetectorConfig",
    "ForegroundDetector",
    "LineCrossingCounter",
    "Track",
    "Tracker",
    "TrackerConfig",
    "VehicleClassifier",
    "extract_features",
]

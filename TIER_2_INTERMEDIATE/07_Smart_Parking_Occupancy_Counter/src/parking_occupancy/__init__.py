"""Fixed-camera parking-bay occupancy estimation with classical computer vision."""

from .rois import BayRoi, RoiError, load_rois, save_rois
from .features import FEATURE_NAMES, FrameError, FrameContext, BayFeatures, extract_features
from .scoring import LinearScoreModel, load_detector, save_detector
from .classify import ThresholdClassifier
from .smoothing import HysteresisVoteSmoother, BayState
from .pipeline import BayObservation, FrameResult, OccupancyPipeline
from .timeline import TimelineRecorder

__all__ = [
    "BayRoi",
    "RoiError",
    "load_rois",
    "save_rois",
    "FEATURE_NAMES",
    "FrameError",
    "FrameContext",
    "BayFeatures",
    "extract_features",
    "LinearScoreModel",
    "load_detector",
    "save_detector",
    "ThresholdClassifier",
    "HysteresisVoteSmoother",
    "BayState",
    "BayObservation",
    "FrameResult",
    "OccupancyPipeline",
    "TimelineRecorder",
]

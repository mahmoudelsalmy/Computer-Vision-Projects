"""Frame-by-frame occupancy pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .classify import ThresholdClassifier
from .features import BayFeatures, FrameContext
from .rois import BayRoi
from .scoring import LinearScoreModel
from .smoothing import HysteresisVoteSmoother


@dataclass(frozen=True)
class BayObservation:
    bay_id: str
    score: float
    raw_occupied: bool
    smoothed_occupied: bool
    features: BayFeatures


@dataclass(frozen=True)
class FrameResult:
    frame_index: int
    timestamp_s: float | None
    observations: tuple[BayObservation, ...]
    occupied_count: int
    occupancy_rate: float


class OccupancyPipeline:
    """Turns frames into per-bay occupancy observations."""

    def __init__(self, rois: Sequence[BayRoi], model: LinearScoreModel,
                 classifier: ThresholdClassifier, smoother: HysteresisVoteSmoother | None = None,
                 canny_low: int = 60, canny_high: int = 140) -> None:
        if not rois:
            raise ValueError("at least one bay ROI is required")
        self.rois = list(rois)
        self.model = model
        self.classifier = classifier
        self.smoother = smoother if smoother is not None else HysteresisVoteSmoother(classifier)
        if self.smoother.classifier != classifier:
            raise ValueError("the smoother must use the same classifier as the pipeline")
        self.canny_low = canny_low
        self.canny_high = canny_high
        self._frame_index = 0

    def process(self, frame: np.ndarray, timestamp_s: float | None = None,
                frame_index: int | None = None) -> FrameResult:
        context = FrameContext(frame, self.canny_low, self.canny_high)
        index = self._frame_index if frame_index is None else int(frame_index)
        self._frame_index = index + 1

        observations = []
        occupied = 0
        for roi in self.rois:
            features = context.features(roi)
            score = self.model.score(features)
            state = self.smoother.update(roi.bay_id, score)
            occupied += int(state.smoothed_occupied)
            observations.append(
                BayObservation(
                    bay_id=roi.bay_id,
                    score=score,
                    raw_occupied=state.raw_occupied,
                    smoothed_occupied=state.smoothed_occupied,
                    features=features,
                )
            )

        total = len(observations)
        return FrameResult(
            frame_index=index,
            timestamp_s=timestamp_s,
            observations=tuple(observations),
            occupied_count=occupied,
            occupancy_rate=occupied / total if total else 0.0,
        )

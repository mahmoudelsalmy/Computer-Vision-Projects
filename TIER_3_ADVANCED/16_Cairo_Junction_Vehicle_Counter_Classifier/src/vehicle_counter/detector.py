"""Foreground (moving vehicle) detection.

Stage 1 of the pipeline: a Mixture of Gaussians background model (MOG2) marks
pixels that differ from the learned background, morphology removes speckle and
fills small holes inside a vehicle, and contour filtering drops blobs that are
too small, too large or too thin to be a vehicle.

The detector is intentionally stateless with respect to identity: it only
reports per-frame bounding boxes. Identity is the tracker's job.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """A single foreground blob that passed the contour filters."""

    x: int
    y: int
    w: int
    h: int
    area: float
    fill_ratio: float = 0.0

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def centroid(self) -> Tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return (self.x + self.w / 2.0, float(self.y + self.h))


@dataclass
class DetectorConfig:
    """Parameters of the MOG2 detector and the contour filter."""

    history: int = 500
    var_threshold: float = 16.0
    #: Shadow suppression is off by default: on this footage the vehicles are
    #: dark and MOG2 labels many of them as shadows, losing most detections.
    detect_shadows: bool = False
    learning_rate: float = -1.0
    open_kernel: int = 3
    close_kernel: int = 5
    dilate_iterations: int = 0
    min_area: int = 60
    max_area: int = 20000
    min_fill_ratio: float = 0.30
    min_aspect: float = 0.25
    max_aspect: float = 4.0
    min_width: int = 4
    min_height: int = 4
    warmup_frames: int = 4
    #: Optional polygon (image coordinates) restricting the search region.
    roi: Optional[Sequence[Tuple[int, int]]] = None

    def __post_init__(self) -> None:
        if self.min_area <= 0:
            raise ValueError("min_area must be positive")
        if self.max_area <= self.min_area:
            raise ValueError("max_area must be larger than min_area")
        for name in ("open_kernel", "close_kernel"):
            value = getattr(self, name)
            if value < 0 or value % 2 == 0:
                raise ValueError(f"{name} must be zero or a positive odd number")


class ForegroundDetector:
    """MOG2 foreground detector with morphology and contour filtering."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=self.config.history,
            varThreshold=self.config.var_threshold,
            detectShadows=self.config.detect_shadows,
        )
        self._open = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.open_kernel,) * 2)
            if self.config.open_kernel
            else None
        )
        self._close = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.close_kernel,) * 2)
            if self.config.close_kernel
            else None
        )
        self._frames_seen = 0

    # -- mask ---------------------------------------------------------------
    @staticmethod
    def _validate_frame(frame: np.ndarray) -> np.ndarray:
        if frame is None:
            raise ValueError("frame is None")
        if not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a numpy array")
        if frame.size == 0:
            raise ValueError("frame is empty")
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 1:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"unsupported frame shape {frame.shape}")
        return frame

    def mask(self, frame: np.ndarray) -> np.ndarray:
        """Return the cleaned binary foreground mask (uint8, 0 or 255)."""
        frame = self._validate_frame(frame)
        raw = self._bg.apply(frame, learningRate=self.config.learning_rate)
        # MOG2 marks shadows as 127 when detect_shadows is on; drop them.
        fg = np.where(raw == 255, 255, 0).astype(np.uint8)
        if self._open is not None:
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._open)
        if self._close is not None:
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._close)
        if self.config.dilate_iterations:
            kernel = np.ones((3, 3), np.uint8)
            fg = cv2.dilate(fg, kernel, iterations=self.config.dilate_iterations)
        if self.config.roi is not None:
            roi_mask = np.zeros_like(fg)
            cv2.fillPoly(roi_mask, [np.asarray(self.config.roi, dtype=np.int32)], 255)
            fg = cv2.bitwise_and(fg, roi_mask)
        self._frames_seen += 1
        return fg

    # -- detections ---------------------------------------------------------
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Return the blobs of one frame that pass every contour filter."""
        fg = self.mask(frame)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Detection] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.config.min_area or area > self.config.max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < self.config.min_width or h < self.config.min_height:
                continue
            aspect = w / float(h)
            if aspect < self.config.min_aspect or aspect > self.config.max_aspect:
                continue
            fill = area / float(w * h)
            if fill < self.config.min_fill_ratio:
                continue
            detections.append(Detection(x, y, w, h, area, fill))
        detections.sort(key=lambda d: d.area, reverse=True)
        return detections

    def prime(self, frame: np.ndarray, times: int = 5) -> None:
        """Seed the background model with one frame before the video starts.

        Without priming, the first frames of a 53-frame clip are spent learning
        the background, and the model reports large amounts of noise exactly
        where the counting starts.
        """
        frame = self._validate_frame(frame)
        for _ in range(max(1, int(times))):
            self._bg.apply(frame, learningRate=1.0)

    def is_warming_up(self) -> bool:
        """True while the background model is still absorbing the first frames."""
        return self._frames_seen < self.config.warmup_frames

    def reset(self) -> None:
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=self.config.history,
            varThreshold=self.config.var_threshold,
            detectShadows=self.config.detect_shadows,
        )
        self._frames_seen = 0

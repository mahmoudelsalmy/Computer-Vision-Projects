"""Threshold classifier that turns an occupancy score into a decision.

The classifier owns the threshold, the polarity (which side of the threshold
means "occupied") and the score scale used to express the hysteresis band as a
relative quantity, so the same smoother settings transfer between scenes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ThresholdClassifier:
    """Occupied when ``score > threshold`` (``polarity='>'``) or ``<`` (``'<'``)."""

    threshold: float
    polarity: str = ">"
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.polarity not in (">", "<"):
            raise ValueError(f"polarity must be '>' or '<', got {self.polarity!r}")
        if not np.isfinite(self.threshold):
            raise ValueError(f"threshold must be finite, got {self.threshold!r}")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError(f"scale must be positive and finite, got {self.scale!r}")

    def decide(self, score: float) -> bool:
        if self.polarity == ">":
            return bool(score > self.threshold)
        return bool(score < self.threshold)

    def margin(self, score: float) -> float:
        """Signed distance from the threshold in units of the score scale.

        Positive means "on the occupied side". Normalising by the calibration
        score spread keeps the hysteresis band comparable across scenes.
        """
        signed = (score - self.threshold) if self.polarity == ">" else (self.threshold - score)
        return float(signed / self.scale)

    def to_dict(self) -> dict:
        return {
            "threshold": float(self.threshold),
            "polarity": self.polarity,
            "scale": float(self.scale),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ThresholdClassifier":
        try:
            return cls(
                threshold=float(payload["threshold"]),
                polarity=str(payload.get("polarity", ">")),
                scale=float(payload.get("scale", 1.0)),
            )
        except KeyError as exc:
            raise ValueError(f"classifier definition is missing key {exc}") from exc

    @classmethod
    def calibrate(cls, scores: Sequence[float], labels: Sequence[int],
                  candidates: int = 400) -> "ThresholdClassifier":
        """Pick the threshold and polarity that maximise balanced accuracy.

        Balanced accuracy is the mean of occupied recall and empty recall, so a
        lot that is 90 % full cannot be "solved" by always answering occupied.
        The score scale is set to the standard deviation of the calibration
        scores, which fixes the meaning of the smoother's hysteresis band.
        """
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if scores.size != labels.size:
            raise ValueError("scores and labels must have the same length")
        if scores.size == 0:
            raise ValueError("cannot calibrate on an empty sample")
        if not np.isfinite(scores).all():
            raise ValueError("scores contain non-finite values")
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError("calibration labels must contain both 0 and 1")

        low, high = float(scores.min()), float(scores.max())
        if high <= low:
            raise ValueError("all calibration scores are identical")
        spread = float(scores.std())
        scale = spread if spread > 1e-9 else (high - low)

        cut_points = np.linspace(low, high, int(candidates) + 2)[1:-1]
        best: tuple[float, str, float] | None = None
        for polarity in (">", "<"):
            for cut in cut_points:
                predicted = scores > cut if polarity == ">" else scores < cut
                balanced = _balanced_accuracy(predicted, labels)
                if best is None or balanced > best[0]:
                    best = (balanced, polarity, float(cut))
        assert best is not None
        return cls(threshold=best[2], polarity=best[1], scale=scale)


def _balanced_accuracy(predicted: np.ndarray, labels: np.ndarray) -> float:
    occupied = labels == 1
    empty = ~occupied
    occupied_recall = float(predicted[occupied].mean()) if occupied.any() else 0.0
    empty_recall = float((~predicted[empty]).mean()) if empty.any() else 0.0
    return 0.5 * (occupied_recall + empty_recall)

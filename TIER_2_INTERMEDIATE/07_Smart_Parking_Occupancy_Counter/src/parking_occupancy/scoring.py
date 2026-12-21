"""Linear occupancy score over the handcrafted bay features.

The score is a logistic-linear combination of standardised features. The
weights are fitted on a labelled calibration sequence (``scripts/evaluate.py``)
and shipped as ``models/score_model.json``; nothing is learned at run time
unless a calibration sample is supplied.

A single threshold on this score is what :class:`~parking_occupancy.classify.ThresholdClassifier`
turns into an occupied/empty decision, and what the temporal smoother gates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .classify import ThresholdClassifier
from .features import FEATURE_NAMES, BayFeatures


@dataclass(frozen=True)
class LinearScoreModel:
    """Logistic-linear score ``bias + sum(w_i * (x_i - mean_i) / scale_i)``."""

    weights: tuple[float, ...]
    bias: float
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self) -> None:
        size = len(self.feature_names)
        for name, value in (("weights", self.weights), ("mean", self.mean), ("scale", self.scale)):
            if len(value) != size:
                raise ValueError(f"{name} must have {size} entries, got {len(value)}")
        if any(not np.isfinite(value) for value in (*self.weights, self.bias, *self.mean)):
            raise ValueError("model parameters must be finite")
        if any(value <= 0 for value in self.scale):
            raise ValueError("feature scales must be positive")

    def score(self, features: BayFeatures) -> float:
        values = np.asarray(features.as_vector(self.feature_names), dtype=float)
        z = (values - np.asarray(self.mean)) / np.asarray(self.scale)
        return float(self.bias + float(np.dot(self.weights, z)))

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.feature_names),
            "weights": [float(value) for value in self.weights],
            "bias": float(self.bias),
            "mean": [float(value) for value in self.mean],
            "scale": [float(value) for value in self.scale],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LinearScoreModel":
        try:
            return cls(
                weights=tuple(float(value) for value in payload["weights"]),
                bias=float(payload["bias"]),
                mean=tuple(float(value) for value in payload["mean"]),
                scale=tuple(float(value) for value in payload["scale"]),
                feature_names=tuple(payload.get("feature_names", FEATURE_NAMES)),
            )
        except KeyError as exc:
            raise ValueError(f"score model is missing key {exc}") from exc

    @classmethod
    def fit(cls, rows: Sequence[Sequence[float]], labels: Sequence[int],
            feature_names: Sequence[str] = FEATURE_NAMES, l2: float = 1e-3,
            iterations: int = 100) -> "LinearScoreModel":
        """Fit the logistic-linear score by Newton iterations with L2 shrinkage."""
        features = np.asarray(rows, dtype=float)
        target = np.asarray(labels, dtype=float)
        if features.ndim != 2 or features.shape[0] != target.size:
            raise ValueError("rows must be a 2-D array with one row per label")
        if features.shape[1] != len(feature_names):
            raise ValueError(f"rows must have {len(feature_names)} columns")
        if target.size < 10:
            raise ValueError("need at least 10 calibration samples")
        if not np.isfinite(features).all():
            raise ValueError("calibration features contain non-finite values")
        if set(np.unique(target)) != {0.0, 1.0}:
            raise ValueError("calibration labels must contain both 0 and 1")

        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale < 1e-9] = 1.0
        design = np.hstack([np.ones((features.shape[0], 1)), (features - mean) / scale])

        weights = np.zeros(design.shape[1])
        penalty = np.full(design.shape[1], l2)
        penalty[0] = 0.0
        for _ in range(int(iterations)):
            logits = design @ weights
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            gradient = design.T @ (probabilities - target) / target.size + penalty * weights
            curvature = (design * (probabilities * (1 - probabilities))[:, None]).T @ design / target.size
            curvature += np.diag(penalty)
            weights -= np.linalg.solve(curvature, gradient)

        return cls(
            weights=tuple(float(value) for value in weights[1:]),
            bias=float(weights[0]),
            mean=tuple(float(value) for value in mean),
            scale=tuple(float(value) for value in scale),
            feature_names=tuple(feature_names),
        )


def save_detector(path: str | Path, model: LinearScoreModel, classifier: ThresholdClassifier,
                  provenance: dict | None = None) -> Path:
    """Write score model, decision threshold and provenance to one JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.to_dict(),
        "classifier": classifier.to_dict(),
        "provenance": provenance or {},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_detector(path: str | Path) -> tuple[LinearScoreModel, ThresholdClassifier, dict]:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"detector file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"detector file {path} is not valid JSON: {exc}") from exc
    try:
        model = LinearScoreModel.from_dict(payload["model"])
        classifier = ThresholdClassifier.from_dict(payload["classifier"])
    except KeyError as exc:
        raise ValueError(f"detector file {path} is missing key {exc}") from exc
    return model, classifier, payload.get("provenance", {})

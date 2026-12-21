"""Vehicle-type classification from a tracked bounding-box crop.

The footage this project is evaluated on is 320x240 CCTV: a car is roughly
20x14 pixels and a truck roughly 28x22. There is no public vehicle-type label
for it, so a deep backbone cannot be fine-tuned honestly on the data that is
available. The classifier here is therefore a small, fully documented model
that can be trained on a few hundred hand-labelled crops and evaluated on
held-out clips:

* **Features (100 values).**
  - 8x8 grayscale appearance, per-crop mean/std normalised (64).
  - A coarse HOG descriptor on a 16x16 copy: 2x2 cells, 8 orientation bins,
    per-cell L2 normalised (32).
  - Geometry: box width and height divided by the expected size of a car at the
    same row (2), box aspect ratio (1) and box area as a fraction of the frame
    (1).

  The two perspective-normalised values are what make size informative. Raw box
  size mostly measures distance from the camera: in the labelled data the median
  box is 37x29 px for a car and 38x32 px for a truck, which is no separation at
  all. Once divided by the expected size at the same row, trucks sit at about
  1.2x the expected car size and cars at about 0.95x.
* **Model.** Multinomial logistic regression (softmax) fitted with Adam,
  class-balanced weights and L2 regularisation. Trained in NumPy only, so the
  whole pipeline has no deep-learning dependency.

The geometry features matter because a truck in this view is both taller and
wider than a car; the appearance features separate vans and buses from cars.
The model is small on purpose: with a few hundred labelled crops, anything
larger would memorise the training clips.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CLASSES: Tuple[str, ...] = ("car", "bus_truck", "motorcycle")

APPEARANCE_SIZE = 8
HOG_SIZE = 16
HOG_CELLS = 2
HOG_BINS = 8
FEATURE_VERSION = "v2"
N_FEATURES = APPEARANCE_SIZE ** 2 + HOG_CELLS * HOG_CELLS * HOG_BINS + 4


# ---------------------------------------------------------------------------
# perspective model
# ---------------------------------------------------------------------------
@dataclass
class PerspectiveModel:
    """How a vehicle's apparent size grows towards the bottom of the frame.

    Box size on its own says nothing about vehicle type: a distant truck and a
    nearby car can have the same bounding box. Fitting ``width = a + b * y`` and
    ``height = c + d * y`` on the labelled crops gives the expected size of an
    ordinary car at every row, so ``observed / expected`` is a scale that is
    comparable across the frame. On this footage a truck sits at roughly 1.2x
    the expected car size, which a raw box size cannot express.
    """

    width_intercept: float = 19.0
    width_slope: float = 0.12
    height_intercept: float = 17.0
    height_slope: float = 0.08

    def expected_width(self, y: float) -> float:
        return max(self.width_intercept + self.width_slope * float(y), 1e-3)

    def expected_height(self, y: float) -> float:
        return max(self.height_intercept + self.height_slope * float(y), 1e-3)

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.width_intercept, self.width_slope, self.height_intercept, self.height_slope],
            dtype=np.float64,
        )

    @classmethod
    def from_array(cls, values: Sequence[float]) -> "PerspectiveModel":
        w0, w1, h0, h1 = (float(v) for v in values)
        return cls(w0, w1, h0, h1)

    @classmethod
    def fit(cls, boxes: Sequence[Sequence[float]]) -> "PerspectiveModel":
        """Least-squares fit of box size against row, from ``(x, y, w, h)`` boxes."""
        ys = np.array([float(b[1]) for b in boxes])
        ws = np.array([float(b[2]) for b in boxes])
        hs = np.array([float(b[3]) for b in boxes])
        design = np.vstack([np.ones_like(ys), ys]).T
        width_fit = np.linalg.lstsq(design, ws, rcond=None)[0]
        height_fit = np.linalg.lstsq(design, hs, rcond=None)[0]
        return cls(float(width_fit[0]), float(width_fit[1]),
                   float(height_fit[0]), float(height_fit[1]))


# ---------------------------------------------------------------------------
# cropping and features
# ---------------------------------------------------------------------------
def crop_vehicle(
    frame: np.ndarray,
    bbox: Sequence[float],
    padding: float = 0.08,
) -> np.ndarray:
    """Return the BGR crop of ``bbox`` grown by ``padding`` and clipped to the frame."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame must be a non-empty numpy array")
    height, width = frame.shape[:2]
    x, y, w, h = (float(v) for v in bbox)
    if w <= 0 or h <= 0:
        raise ValueError("bbox must have positive width and height")
    pad_x = padding * w
    pad_y = padding * h
    x0 = int(max(0, np.floor(x - pad_x)))
    y0 = int(max(0, np.floor(y - pad_y)))
    x1 = int(min(width, np.ceil(x + w + pad_x)))
    y1 = int(min(height, np.ceil(y + h + pad_y)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("bbox lies outside the frame")
    return frame[y0:y1, x0:x1].copy()


def _hog_lite(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx) % np.pi
    bins = np.minimum((angle / np.pi * HOG_BINS).astype(np.int32), HOG_BINS - 1)
    cell = HOG_SIZE // HOG_CELLS
    histograms = []
    for row in range(HOG_CELLS):
        for col in range(HOG_CELLS):
            rows = slice(row * cell, (row + 1) * cell)
            cols = slice(col * cell, (col + 1) * cell)
            hist = np.bincount(
                bins[rows, cols].ravel(),
                weights=magnitude[rows, cols].ravel(),
                minlength=HOG_BINS,
            ).astype(np.float32)
            histograms.append(hist / (np.linalg.norm(hist) + 1e-6))
    return np.concatenate(histograms)


def extract_features(
    crop: np.ndarray,
    bbox: Sequence[float],
    frame_size: Tuple[float, float],
    perspective: Optional[PerspectiveModel] = None,
) -> np.ndarray:
    """Build the 100-value feature vector for one vehicle crop.

    ``bbox`` is the vehicle box ``(x, y, w, h)`` in frame pixels; ``y`` is used
    by the perspective model, so the same physical vehicle produces the same
    scale feature wherever it appears in the frame.
    """
    if crop is None or crop.size == 0:
        raise ValueError("crop is empty")
    perspective = perspective or PerspectiveModel()
    frame_w, frame_h = frame_size
    x, y, w, h = (float(v) for v in bbox)
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    appearance = cv2.resize(gray, (APPEARANCE_SIZE, APPEARANCE_SIZE), interpolation=cv2.INTER_AREA)
    appearance = appearance.astype(np.float32)
    appearance = (appearance - appearance.mean()) / (appearance.std() + 1e-6)
    hog = _hog_lite(gray)
    frame_area = max(float(frame_w) * float(frame_h), 1.0)
    geometry = np.array(
        [
            w / perspective.expected_width(y),
            h / perspective.expected_height(y),
            w / max(h, 1.0),
            w * h / frame_area,
        ],
        dtype=np.float32,
    )
    return np.concatenate([appearance.ravel(), hog, geometry]).astype(np.float32)


# ---------------------------------------------------------------------------
# softmax model
# ---------------------------------------------------------------------------
def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class TrainingReport:
    epochs: int
    final_loss: float
    train_accuracy: float
    n_samples: int
    class_counts: Dict[str, int]


class VehicleClassifier:
    """Multinomial logistic regression over :func:`extract_features` vectors."""

    def __init__(
        self,
        weights: np.ndarray,
        bias: np.ndarray,
        mean: np.ndarray,
        scale: np.ndarray,
        classes: Sequence[str] = CLASSES,
        feature_version: str = FEATURE_VERSION,
        report: Optional[Dict[str, object]] = None,
        perspective: Optional[PerspectiveModel] = None,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.classes = tuple(classes)
        self.feature_version = feature_version
        self.report = report or {}
        self.perspective = perspective or PerspectiveModel()
        if self.weights.shape != (N_FEATURES, len(self.classes)):
            raise ValueError(
                f"weights must have shape ({N_FEATURES}, {len(self.classes)}), "
                f"got {self.weights.shape}"
            )
        if self.feature_version != FEATURE_VERSION:
            raise ValueError(
                f"model feature version {self.feature_version} does not match {FEATURE_VERSION}"
            )

    # -- inference ----------------------------------------------------------
    def predict_proba_features(self, features: np.ndarray) -> np.ndarray:
        features = np.atleast_2d(np.asarray(features, dtype=np.float64))
        standardised = (features - self.mean) / self.scale
        return _softmax(standardised @ self.weights + self.bias)

    def predict_proba(
        self,
        crops: Iterable[np.ndarray],
        boxes: Iterable[Sequence[float]],
        frame_size: Tuple[int, int],
    ) -> np.ndarray:
        rows = [
            extract_features(crop, box, frame_size, self.perspective)
            for crop, box in zip(crops, boxes)
        ]
        return self.predict_proba_features(np.vstack(rows))

    def predict(self, features: np.ndarray) -> List[str]:
        proba = self.predict_proba_features(features)
        return [self.classes[int(i)] for i in proba.argmax(axis=1)]

    def classify_crop(
        self, frame: np.ndarray, bbox: Sequence[float], padding: float = 0.08
    ) -> Tuple[str, float]:
        """Convenience helper for one box: returns ``(label, probability)``."""
        crop = crop_vehicle(frame, bbox, padding=padding)
        frame_h, frame_w = frame.shape[:2]
        features = extract_features(crop, bbox, (frame_w, frame_h), self.perspective)
        proba = self.predict_proba_features(features)[0]
        index = int(proba.argmax())
        return self.classes[index], float(proba[index])

    # -- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        """Write the model as plain arrays.

        The class names go in as a fixed-width unicode array, so the archive
        holds no Python objects and loading it never has to unpickle anything.
        """
        np.savez(
            path,
            weights=self.weights,
            bias=self.bias,
            mean=self.mean,
            scale=self.scale,
            classes=np.asarray(self.classes, dtype=str),
            feature_version=np.asarray(self.feature_version, dtype=str),
            perspective=self.perspective.as_array(),
        )

    @classmethod
    def load(cls, path: str) -> "VehicleClassifier":
        # allow_pickle stays off: a model file is data, and unpickling one runs
        # whatever code it names. An archive written by the old saver (object
        # arrays) fails here instead of being loaded, and has to be retrained.
        with np.load(path, allow_pickle=False) as data:
            return cls(
                weights=data["weights"],
                bias=data["bias"],
                mean=data["mean"],
                scale=data["scale"],
                classes=[str(c) for c in data["classes"]],
                feature_version=str(data["feature_version"]),
                perspective=PerspectiveModel.from_array(data["perspective"])
                if "perspective" in data else None,
            )


def train_softmax(
    features: np.ndarray,
    labels: Sequence[str],
    classes: Sequence[str] = CLASSES,
    epochs: int = 600,
    learning_rate: float = 0.05,
    l2: float = 1e-3,
    seed: int = 0,
    class_weights: bool = True,
    perspective: Optional[PerspectiveModel] = None,
) -> Tuple[VehicleClassifier, TrainingReport]:
    """Fit :class:`VehicleClassifier` on precomputed features.

    Adam with a fixed learning rate; the data set is small enough that this is
    both fast and reproducible (the seed is fixed).
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != N_FEATURES:
        raise ValueError(f"features must have shape (n, {N_FEATURES})")
    if len(labels) != features.shape[0]:
        raise ValueError("features and labels length mismatch")
    classes = tuple(classes)
    class_index = {name: i for i, name in enumerate(classes)}
    unknown = sorted({label for label in labels if label not in class_index})
    if unknown:
        raise ValueError(f"labels not in classes: {unknown}")
    y = np.array([class_index[label] for label in labels], dtype=np.int64)

    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = (features - mean) / scale

    n_samples, n_features = x.shape
    n_classes = len(classes)
    weights = np.zeros((n_features, n_classes))
    bias = np.zeros(n_classes)

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if class_weights:
        sample_weights = np.where(
            counts[y] > 0, n_samples / (n_classes * np.maximum(counts[y], 1)), 0.0
        )
    else:
        sample_weights = np.ones(n_samples)

    m_w = np.zeros_like(weights)
    v_w = np.zeros_like(weights)
    m_b = np.zeros_like(bias)
    v_b = np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    loss = float("inf")
    for step in range(1, epochs + 1):
        logits = x @ weights + bias
        proba = _softmax(logits)
        onehot = np.zeros_like(proba)
        onehot[np.arange(n_samples), y] = 1.0
        residual = (proba - onehot) * sample_weights[:, None]
        grad_w = x.T @ residual / n_samples + l2 * weights
        grad_b = residual.sum(axis=0) / n_samples
        m_w = beta1 * m_w + (1 - beta1) * grad_w
        v_w = beta2 * v_w + (1 - beta2) * grad_w ** 2
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_b = beta2 * v_b + (1 - beta2) * grad_b ** 2
        m_w_hat = m_w / (1 - beta1 ** step)
        v_w_hat = v_w / (1 - beta2 ** step)
        m_b_hat = m_b / (1 - beta1 ** step)
        v_b_hat = v_b / (1 - beta2 ** step)
        weights -= learning_rate * m_w_hat / (np.sqrt(v_w_hat) + eps)
        bias -= learning_rate * m_b_hat / (np.sqrt(v_b_hat) + eps)
        loss = float(-np.mean(np.log(proba[np.arange(n_samples), y] + 1e-12) * sample_weights))
        loss += 0.5 * l2 * float(np.sum(weights ** 2))

    final_proba = _softmax(x @ weights + bias)
    accuracy = float((final_proba.argmax(axis=1) == y).mean())
    model = VehicleClassifier(weights, bias, mean, scale, classes=classes,
                              perspective=perspective)
    report = TrainingReport(
        epochs=epochs,
        final_loss=loss,
        train_accuracy=accuracy,
        n_samples=int(n_samples),
        class_counts={name: int(counts[i]) for i, name in enumerate(classes)},
    )
    model.report = report.__dict__.copy()
    return model, report

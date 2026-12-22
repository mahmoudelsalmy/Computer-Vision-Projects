"""HOG features with a linear SVM: a learned baseline for the vehicle stage.

The handcrafted stage in ``vehicle_edges`` decides from edges and geometry. This
module is the honest comparison: the classic Dalal-Triggs pipeline, trained on
labelled data instead of designed by hand.

- **Features**: a HOG descriptor over a 64x48 window (8x8 cells, 2x2 blocks, 8 px
  block stride, 9 orientation bins), 1260 values per window. A vehicle box is
  resized to the window, so the descriptor sees appearance, not geometry.
- **Classifier**: a linear support vector machine (OpenCV's SMO solver, fixed
  C = 0.01). The weight vector is recovered from the model exactly, by
  reading the raw decision value of each unit vector, and is divided by its norm
  so a decision value is a distance from the hyperplane in margin units.
- **Proposals**: a sliding window over a scale pyramid, scored for every window
  position in one matrix multiply per scale, followed by greedy non-maximum
  suppression.

The detector is trained from KITTI training frames and evaluated on held-out
frames by ``scripts/evaluate_kitti_road.py``; that script owns the training,
validation-threshold selection and evaluation protocol.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Descriptor geometry. The window is wider than tall because a vehicle seen from
# behind or at an angle is wider than it is tall.
WINDOW_SIZE = (64, 48)
CELL_SIZE = (8, 8)
BLOCK_SIZE = (16, 16)
BLOCK_STRIDE = (8, 8)
ORIENTATIONS = 9
DESCRIPTOR_SIZE = 1260  # (7 x 5 blocks) x (2 x 2 cells) x 9 bins

# Sliding window.
WIN_STRIDE = (8, 8)
SCALES = (1.0, 1.15, 1.32, 1.52, 1.75, 2.0, 2.3, 2.65, 3.05)
NMS_IOU = 0.4
# Suppression is quadratic in the number of surviving windows, so at most this
# many of the strongest are suppressed. A frame with more than this many windows
# above the threshold is below any usable operating point anyway.
MAX_WINDOWS = 2000

# Training-set construction. A vehicle box is cropped at several context margins
# and each crop is also mirrored, which is the cheapest augmentation that is
# still physically meaningful: a mirrored vehicle is a vehicle.
POSITIVE_MARGINS = (0.0, 0.08, 0.16)
MIRROR_POSITIVES = True
POSITIVE_MARGIN = 0.08
MIN_CROP_PX = 24
NEGATIVE_IOU = 0.2
HARD_NEGATIVE_IOU = 0.3

# Linear SVM.
SVM_C = 0.01
SVM_MAX_ITERATIONS = 20000


def descriptor() -> cv2.HOGDescriptor:
    """A HOG descriptor with the parameters this module documents."""
    return cv2.HOGDescriptor(
        WINDOW_SIZE, BLOCK_SIZE, BLOCK_STRIDE, CELL_SIZE, ORIENTATIONS
    )


def features(crop: np.ndarray, hog: cv2.HOGDescriptor | None = None) -> np.ndarray:
    """HOG feature vector of one crop, resized to the window size."""
    if crop is None or crop.size == 0:
        raise ValueError("crop is empty")
    hog = descriptor() if hog is None else hog
    resized = cv2.resize(crop, WINDOW_SIZE, interpolation=cv2.INTER_AREA)
    return hog.compute(resized).ravel().astype(np.float32)


def crop_box(frame: np.ndarray, box, margin: float = 0.0) -> np.ndarray | None:
    """Crop ``box`` from ``frame`` with an optional margin, clipped to the frame."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    pad_x = (x2 - x1) * margin
    pad_y = (y2 - y1) * margin
    x1 = int(max(0, np.floor(x1 - pad_x)))
    y1 = int(max(0, np.floor(y1 - pad_y)))
    x2 = int(min(width, np.ceil(x2 + pad_x)))
    y2 = int(min(height, np.ceil(y2 + pad_y)))
    if x2 - x1 < MIN_CROP_PX // 2 or y2 - y1 < MIN_CROP_PX // 2:
        return None
    return frame[y1:y2, x1:x2]


def box_iou(first, second) -> float:
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes."""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = float((x2 - x1) * (y2 - y1))
    union = (
        float(max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1]))
        + float(max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1]))
        - intersection
    )
    return intersection / union if union > 0 else 0.0


@dataclass
class LinearSVM:
    """A linear SVM whose weights are kept as a plain vector."""

    weights: np.ndarray
    bias: float

    def decision(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Decision value per row of ``feature_matrix``, in margin units."""
        return feature_matrix @ self.weights + self.bias


def train_linear_svm(
    feature_matrix: np.ndarray,
    labels: np.ndarray,
    c: float = SVM_C,
    max_iterations: int = SVM_MAX_ITERATIONS,
) -> LinearSVM:
    """Train a linear SVM and return its weights and bias as plain numbers.

    ``labels`` are +1 for a vehicle and -1 for background. OpenCV's SMO solver
    trains the model; the weight vector is then read back exactly, because a
    linear decision function evaluated on the unit vectors gives each weight plus
    the bias. The weights are divided by their norm so a decision value is a
    distance from the hyperplane in margin units, which makes a threshold
    comparable across models and training sets.
    """
    features = np.asarray(feature_matrix, dtype=np.float32)
    targets = np.asarray(labels, dtype=np.int32).ravel()
    if features.ndim != 2:
        raise ValueError("feature_matrix must be 2-D")
    if features.shape[0] != targets.size:
        raise ValueError("feature_matrix and labels must have the same length")

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(float(c))
    svm.setTermCriteria(
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, int(max_iterations), 1e-6)
    )
    svm.train(features, cv2.ml.ROW_SAMPLE, targets)

    def raw(matrix: np.ndarray) -> np.ndarray:
        _, values = svm.predict(np.asarray(matrix, dtype=np.float32), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
        return values.ravel().astype(np.float64)

    dimension = features.shape[1]
    bias = float(raw(np.zeros((1, dimension), dtype=np.float32))[0])
    weights = raw(np.eye(dimension, dtype=np.float32)) - bias
    # OpenCV's raw output is signed so that the class labelled -1 scores positive
    # (checked on separable data), which is the opposite of the convention here.
    weights = -weights
    bias = -bias

    norm = float(np.linalg.norm(weights))
    if norm > 0:
        weights = weights / norm
        bias = bias / norm
    return LinearSVM(weights=weights.astype(np.float32), bias=bias)


def build_training_set(
    frames,
    labels_per_frame,
    rng: np.random.Generator,
    negatives_per_frame: int = 8,
    vehicle_classes=("Car", "Van", "Truck"),
    max_truncation: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect positive and negative crops from labelled frames.

    ``frames`` is a sequence of BGR images and ``labels_per_frame`` a sequence of
    label dicts with ``type``, ``truncation`` and ``box``. A positive is a vehicle
    box with 8% context; a negative is a random crop that overlaps no vehicle by
    more than 0.2 IoU.
    """
    hog = descriptor()
    positives: list[np.ndarray] = []
    negatives: list[np.ndarray] = []

    for frame, labels in zip(frames, labels_per_frame):
        vehicles = [
            label
            for label in labels
            if label["type"] in vehicle_classes and label["truncation"] <= max_truncation
        ]
        for label in vehicles:
            for margin in POSITIVE_MARGINS:
                crop = crop_box(frame, label["box"], margin)
                if crop is None:
                    continue
                positives.append(features(crop, hog))
                if MIRROR_POSITIVES:
                    positives.append(features(cv2.flip(crop, 1), hog))

        height, width = frame.shape[:2]
        attempts = 0
        taken = 0
        while taken < negatives_per_frame and attempts < negatives_per_frame * 8:
            attempts += 1
            box_width = int(rng.integers(40, 260))
            aspect = rng.uniform(0.8, 2.2)
            box_height = int(box_width / aspect)
            if box_height >= height - 10:
                continue
            x1 = int(rng.integers(0, max(1, width - box_width)))
            y1 = int(rng.integers(int(0.35 * height), max(int(0.35 * height) + 1, height - box_height)))
            box = (x1, y1, x1 + box_width, y1 + box_height)
            if any(box_iou(box, label["box"]) > NEGATIVE_IOU for label in vehicles):
                continue
            crop = frame[y1 : y1 + box_height, x1 : x1 + box_width]
            if crop.size == 0:
                continue
            negatives.append(features(crop, hog))
            taken += 1

    features_matrix = np.vstack(positives + negatives)
    labels = np.concatenate(
        [np.ones(len(positives), dtype=np.float32), -np.ones(len(negatives), dtype=np.float32)]
    )
    return features_matrix, labels


def sliding_window_scores(frame: np.ndarray, svm: LinearSVM) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Score every window of a scale pyramid.

    Returns the window boxes and their SVM decision values. One matrix multiply
    per scale covers every window position at that scale.
    """
    hog = descriptor()
    boxes: list[tuple[int, int, int, int]] = []
    scores: list[np.ndarray] = []
    height, width = frame.shape[:2]

    for scale in SCALES:
        scaled_width = int(round(width / scale))
        scaled_height = int(round(height / scale))
        if scaled_width < WINDOW_SIZE[0] or scaled_height < WINDOW_SIZE[1]:
            continue
        resized = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA)
        descriptors = hog.compute(resized, winStride=WIN_STRIDE)
        if descriptors is None or descriptors.size == 0:
            continue
        descriptors = descriptors.reshape(-1, DESCRIPTOR_SIZE)
        values = svm.decision(descriptors)

        step_x, step_y = WIN_STRIDE
        columns = (scaled_width - WINDOW_SIZE[0]) // step_x + 1
        for index, value in enumerate(values):
            row = index // columns
            column = index % columns
            x1 = int(round(column * step_x * scale))
            y1 = int(round(row * step_y * scale))
            x2 = int(round((column * step_x + WINDOW_SIZE[0]) * scale))
            y2 = int(round((row * step_y + WINDOW_SIZE[1]) * scale))
            boxes.append((x1, y1, min(width, x2), min(height, y2)))
            scores.append(np.float32(value))
    if not boxes:
        return [], np.empty(0, dtype=np.float32)
    return boxes, np.asarray(scores, dtype=np.float32)


def non_max_suppression(
    boxes: list[tuple[int, int, int, int]],
    scores: np.ndarray,
    iou_threshold: float = NMS_IOU,
) -> list[tuple[tuple[int, int, int, int], float]]:
    """Greedy non-maximum suppression, strongest window first."""
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length")
    if not boxes:
        return []

    order = np.argsort(np.asarray(scores))[::-1]
    coordinates = np.asarray(boxes, dtype=np.float64)[order]
    values = np.asarray(scores, dtype=np.float64)[order]
    x1, y1, x2, y2 = (coordinates[:, i] for i in range(4))
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    kept: list[tuple[tuple[int, int, int, int], float]] = []
    remaining = np.arange(order.size)
    while remaining.size:
        current = remaining[0]
        kept.append((tuple(int(v) for v in coordinates[current]), float(values[current])))
        rest = remaining[1:]
        if rest.size == 0:
            break
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        width = np.maximum(0.0, xx2 - xx1)
        height = np.maximum(0.0, yy2 - yy1)
        intersection = width * height
        union = areas[current] + areas[rest] - intersection
        iou = np.where(union > 0, intersection / np.maximum(union, 1e-9), 0.0)
        remaining = rest[iou <= iou_threshold]
    return kept


def detect_from_scores(
    boxes: list[tuple[int, int, int, int]],
    scores: np.ndarray,
    threshold: float = 0.0,
    max_windows: int = MAX_WINDOWS,
) -> tuple[list[tuple[int, int, int, int]], list[float]]:
    """Threshold and suppress a precomputed set of window scores."""
    if not boxes:
        return [], []
    scores = np.asarray(scores)
    keep = scores >= threshold
    kept_boxes = [box for box, keep_box in zip(boxes, keep) if keep_box]
    kept_scores = scores[keep]
    if kept_boxes and max_windows and kept_scores.size > max_windows:
        strongest = np.argsort(kept_scores)[::-1][:max_windows]
        kept_boxes = [kept_boxes[int(i)] for i in strongest]
        kept_scores = kept_scores[strongest]
    suppressed = non_max_suppression(kept_boxes, kept_scores)
    return [box for box, _ in suppressed], [score for _, score in suppressed]


def detect(
    frame: np.ndarray,
    svm: LinearSVM,
    threshold: float = 0.0,
) -> tuple[list[tuple[int, int, int, int]], list[float]]:
    """Detect vehicles in one BGR frame above an SVM decision threshold."""
    boxes, scores = sliding_window_scores(frame, svm)
    return detect_from_scores(boxes, scores, threshold)


def draw_boxes(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    scores: list[float] | None = None,
    color: tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw detected boxes on a copy of ``frame``."""
    overlay = frame.copy()
    paint = 255 if overlay.ndim == 2 else color
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), paint, thickness)
        if scores is not None and index < len(scores):
            cv2.putText(
                overlay,
                f"{scores[index]:.2f}",
                (x1 + 2, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                paint,
                1,
                cv2.LINE_AA,
            )
    return overlay

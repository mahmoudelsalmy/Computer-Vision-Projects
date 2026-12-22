"""Real-footage evaluation on KITTI.

Two measurements, both on real photographs, both against ground truth published
with the data rather than against a detector's own output:

``vehicles``
    Vehicle-edge detection on KITTI object-detection frames (``image_2``) with
    the published 2D boxes (``label_2``). A detection counts as correct when it
    matches a ground-truth box at IoU >= 0.5.

    Protocol, fixed before any measurement:

    - ground-truth classes: ``Car``, ``Van``, ``Truck``;
    - a ground-truth box qualifies when its truncation is <= 0.3 and both its
      width and its height are >= 30 px. A 30 px wide car is about 40 m ahead at
      KITTI's focal length, which is where an edge-based box detector stops
      having enough edge to work with; truncated boxes have no complete outline;
    - predictions whose centre falls inside a ``DontCare`` box are ignored, as in
      the KITTI benchmark itself;
    - matching is greedy in score order, one ground truth and one prediction per
      match;
    - the frame list is ``docs/results/kitti/vehicle_frames.txt``. Every frame in
      it contains at least one qualifying vehicle, so this run measures precision
      and recall, not the false-positive rate on empty road. The second list,
      ``vehicle_empty_frames.txt``, holds frames with no vehicle label at all and
      measures false positives per frame.

    Two secondary numbers are reported next to the headline pair because they
    explain it: the same metrics over *every* Car/Van/Truck box including small
    and truncated ones, and over the rear-facing subset (absolute KITTI `rotation_y` within 25 degrees
    of 90 degrees), which is the geometry this detector assumes.

``lanes``
    Lane-marking detection on the KITTI Road training frames, compared with the
    published ego-lane masks. For each row of the lower part of the frame the
    mask gives the leftmost and rightmost ego-lane pixel; those two x values are
    the reference for the fitted left and right lines.

    The mask boundary is the edge of the painted ego lane, not the centre of the
    marking, so a systematic offset of up to about one marking width (roughly
    10 px at 10 m) is expected and the signed bias is reported next to the
    absolute error.

Usage (paths point at a local KITTI download; nothing is committed):

    python scripts/evaluate_kitti_road.py --part vehicles \
        --images-dir data/input/kitti/object/training/image_2 \
        --labels-dir data/input/kitti/object/training/label_2 \
        --report-path docs/results/kitti_road_report.json

    python scripts/evaluate_kitti_road.py --part lanes \
        --road-dir data/input/kitti/road/training \
        --report-path docs/results/kitti_road_report.json

Both parts append to the same report when ``--report-path`` is given, so running
them one after the other produces one file with a ``vehicles`` and a ``lanes``
section.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lane_fitting import draw_lanes  # noqa: E402  (path set up above)
from main import detect_lanes  # noqa: E402
from hog_vehicle import (  # noqa: E402
    build_training_set,
    crop_box,
    detect as hog_detect,
    detect_from_scores,
    draw_boxes as hog_draw_boxes,
    features as hog_features,
    sliding_window_scores,
    train_linear_svm,
)
from vehicle_edges import (  # noqa: E402
    SCORE_THRESHOLD,
    VEHICLE_WIDTH_M,
    box_iou,
    detect_vehicle_edges,
    draw_vehicles,
)

RESULTS_DIR = PROJECT_ROOT / "docs" / "results" / "kitti"
VEHICLE_FRAME_LIST = RESULTS_DIR / "vehicle_frames.txt"
EMPTY_FRAME_LIST = RESULTS_DIR / "vehicle_empty_frames.txt"
DEV_FRAME_LIST = RESULTS_DIR / "vehicle_dev_frames.txt"
HOG_TRAIN_FRAME_LIST = RESULTS_DIR / "hog_train_frames.txt"

# Operating point of the learned baseline, chosen on the dev frames only. Scores
# are distances from the SVM hyperplane in margin units, so these thresholds are
# comparable across models.
HOG_THRESHOLD_CANDIDATES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 0.9, 1.2)
HOG_HARD_NEGATIVES_PER_FRAME = 10
HOG_MINING_THRESHOLD = 0.5

VEHICLE_CLASSES = ("Car", "Van", "Truck")
MATCH_IOU = 0.5
VEHICLE_THRESHOLD_CANDIDATES = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
MIN_GT_WIDTH_PX = 30
MIN_GT_HEIGHT_PX = 30
MAX_TRUNCATION = 0.3
# Road-plane tolerance for the vehicle detector on KITTI frames. This is the one
# setting chosen on a separate set of 30 KITTI frames (ids in
# docs/results/kitti/vehicle_dev_frames.txt) and then fixed before the reported run;
# the score threshold is left at the module default rather than tuned on real frames.
BOTTOM_TOLERANCE_FRAC = 0.10
REAR_FACING_MAX_YAW_DEG = 25.0
# KITTI's principal point row, from the P2 matrices of the published calibration
# (identical for every training frame). It is the horizon row of the camera, and
# the vehicle detector's road-plane check needs it.
KITTI_PRINCIPAL_Y = 172.854
KITTI_CAMERA_HEIGHT_M = 1.65

# Rows of the KITTI Road frames used for the lane comparison, as fractions of the
# frame height. They cover the road surface between roughly 8 m and 30 m ahead.
LANE_ROW_RANGE = (0.62, 0.95)
LANE_TOLERANCE_PX = 10.0
# Colour of the ego lane in the published masks, read off the masks themselves:
# the narrow wedge in front of the camera is magenta, and the rest of the road is
# red. Only 24 of the training frames ship an ego-lane mask (the ``um_*``
# sequences); the others have a road mask only and are skipped by the lane part.
EGO_LANE_COLOUR_BGR = (255, 0, 255)


# ---------------------------------------------------------------------------
# KITTI label parsing
# ---------------------------------------------------------------------------


def parse_kitti_labels(path: Path) -> list[dict]:
    """Parse one KITTI label file into dicts.

    Columns: type, truncation, occlusion, alpha, x1, y1, x2, y2, height, width,
    length, x, y, z, yaw.
    """
    labels: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 15:
            continue
        labels.append(
            {
                "type": parts[0],
                "truncation": float(parts[1]),
                "occlusion": int(float(parts[2])),
                "box": (float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])),
                "yaw": float(parts[14]),
            }
        )
    return labels


def qualifying_vehicles(labels: list[dict]) -> list[dict]:
    """Vehicle labels that pass the size and truncation protocol."""
    selected = []
    for label in labels:
        if label["type"] not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = label["box"]
        if label["truncation"] > MAX_TRUNCATION:
            continue
        if (x2 - x1) < MIN_GT_WIDTH_PX or (y2 - y1) < MIN_GT_HEIGHT_PX:
            continue
        selected.append(label)
    return selected


def all_vehicles(labels: list[dict]) -> list[dict]:
    """Every vehicle label, whatever its size or truncation."""
    return [label for label in labels if label["type"] in VEHICLE_CLASSES]


def is_rear_facing(label: dict) -> bool:
    """True when the vehicle shows its rear to the camera.

    The convention was checked against the data rather than assumed: over the
    training labels the box aspect ratio of a car is about 2.6 at
    ``|rotation_y|`` near 0 or 180 degrees, which is its 4.2 m side against a
    1.6 m height, and about 1.4 at ``|rotation_y|`` near 90 degrees, which is its
    1.8 m rear face. A rear view is therefore ``|rotation_y|`` near 90 degrees.
    """
    yaw_deg = abs(math.degrees(label["yaw"]))
    return abs(yaw_deg - 90.0) <= REAR_FACING_MAX_YAW_DEG


def dont_care_boxes(labels: list[dict]) -> list[tuple[float, float, float, float]]:
    return [label["box"] for label in labels if label["type"] == "DontCare"]


def centre_inside(box, region) -> bool:
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def match_boxes(
    ground_truth: list[tuple[float, float, float, float]],
    predictions: list[tuple[int, int, int, int]],
    scores: list[float],
    iou_threshold: float = MATCH_IOU,
) -> list[tuple[int, int, float]]:
    """Greedy score-ordered matching, one ground truth and one prediction per match."""
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1] if scores else []
    used: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for prediction_index in order:
        prediction = predictions[int(prediction_index)]
        best: tuple[int, float] | None = None
        for gt_index, gt_box in enumerate(ground_truth):
            if gt_index in used:
                continue
            iou = box_iou(tuple(int(round(v)) for v in gt_box), prediction)
            if iou >= iou_threshold and (best is None or iou > best[1]):
                best = (gt_index, iou)
        if best is not None:
            used.add(best[0])
            matches.append((best[0], int(prediction_index), best[1]))
    return matches


def choose_vehicle_threshold(rows: list[dict]) -> dict:
    """Choose the highest-F1 dev operating point, breaking ties toward a higher threshold."""
    usable = [row for row in rows if row.get("f1") is not None]
    if not usable:
        raise ValueError("no usable threshold rows")
    return max(usable, key=lambda row: (float(row["f1"]), float(row["threshold"])))


def summarise(rows: list[dict], runtimes_ms: list[float]) -> dict:
    """Aggregate per-frame rows into the reported metrics."""
    gt_total = sum(row["gt"] for row in rows)
    predictions = sum(row["predictions"] for row in rows)
    tp = sum(row["tp"] for row in rows)
    fp = predictions - tp
    fn = gt_total - tp
    ious = [iou for row in rows for iou in row["ious"]]
    return {
        "frames": len(rows),
        "ground_truth": gt_total,
        "predictions": predictions,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": (tp / predictions) if predictions else None,
        "recall": (tp / gt_total) if gt_total else None,
        "f1": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
        "mean_matched_iou": float(np.mean(ious)) if ious else None,
        "median_matched_iou": float(np.median(ious)) if ious else None,
        "false_positives_per_frame": fp / len(rows) if rows else None,
        "runtime_mean_ms": float(np.mean(runtimes_ms)) if runtimes_ms else None,
        "runtime_p95_ms": float(np.percentile(runtimes_ms, 95)) if runtimes_ms else None,
    }


# ---------------------------------------------------------------------------
# Vehicle part
# ---------------------------------------------------------------------------


def select_vehicle_threshold(
    images_dir: Path,
    labels_dir: Path,
    dev_frame_list: Path,
    candidates=VEHICLE_THRESHOLD_CANDIDATES,
) -> dict:
    """Select the handcrafted detector threshold on the separate KITTI dev list."""
    frames, labels_per_frame = load_labelled_frames(images_dir, labels_dir, dev_frame_list)
    cached = []
    for frame, labels in zip(frames, labels_per_frame):
        detection = detect_vehicle_edges(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), score_threshold=-1.0,
            horizon_row=KITTI_PRINCIPAL_Y, camera_height_m=KITTI_CAMERA_HEIGHT_M,
            vehicle_width_m=VEHICLE_WIDTH_M, bottom_tolerance_frac=BOTTOM_TOLERANCE_FRAC,
        )
        ignored = dont_care_boxes(labels)
        pairs = [(box, score) for box, score in zip(detection.boxes, detection.scores)
                 if not any(centre_inside(box, region) for region in ignored)]
        cached.append((pairs, qualifying_vehicles(labels)))

    rows = []
    for threshold in candidates:
        gt_total = predictions = true_positives = 0
        for pairs, labels in cached:
            selected = [(box, score) for box, score in pairs if score >= threshold]
            boxes = [box for box, _ in selected]
            scores = [score for _, score in selected]
            ground_truth = [label["box"] for label in labels]
            matches = match_boxes(ground_truth, boxes, scores)
            gt_total += len(ground_truth)
            predictions += len(boxes)
            true_positives += len(matches)
        fp, fn = predictions - true_positives, gt_total - true_positives
        precision = true_positives / predictions if predictions else 0.0
        recall = true_positives / gt_total if gt_total else 0.0
        denominator = 2 * true_positives + fp + fn
        f1 = 2 * true_positives / denominator if denominator else 0.0
        rows.append({"threshold": float(threshold), "precision": precision,
                     "recall": recall, "f1": f1, "predictions": predictions,
                     "ground_truth": gt_total, "true_positives": true_positives})
    selected = choose_vehicle_threshold(rows)
    return {"dataset": "KITTI dev frames only", "dev_frames": len(frames),
            "selection_metric": "maximum F1; ties prefer the higher threshold",
            "module_default_threshold": SCORE_THRESHOLD,
            "selected_threshold": selected["threshold"], "selected": selected,
            "sweep": rows}


def evaluate_vehicles(
    images_dir: Path,
    labels_dir: Path,
    frame_list: Path,
    out_dir: Path | None = None,
    save_examples: int = 0,
    score_threshold: float = SCORE_THRESHOLD,
) -> dict:
    """Run the vehicle-edge detector on the listed KITTI frames."""
    frame_ids = [line.strip() for line in Path(frame_list).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict] = []
    runtimes_ms: list[float] = []
    secondary_all: list[dict] = []
    secondary_rear: list[dict] = []
    saved: list[str] = []

    for frame_id in frame_ids:
        image_path = Path(images_dir) / f"{frame_id}.png"
        label_path = Path(labels_dir) / f"{frame_id}.txt"
        if not image_path.exists() or not label_path.exists():
            raise FileNotFoundError(f"missing KITTI frame or label for {frame_id}")

        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"cannot read {image_path}")
        labels = parse_kitti_labels(label_path)
        ignored = dont_care_boxes(labels)

        start = time.perf_counter()
        detection = detect_vehicle_edges(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            horizon_row=KITTI_PRINCIPAL_Y,
            camera_height_m=KITTI_CAMERA_HEIGHT_M,
            vehicle_width_m=VEHICLE_WIDTH_M,
            bottom_tolerance_frac=BOTTOM_TOLERANCE_FRAC,
            score_threshold=score_threshold,
        )
        runtimes_ms.append((time.perf_counter() - start) * 1000.0)

        predictions = [box for box in detection.boxes if not any(centre_inside(box, region) for region in ignored)]
        scores = [score for box, score in zip(detection.boxes, detection.scores) if box in predictions]

        def score_subset(subset: list[dict]) -> dict:
            ground_truth = [label["box"] for label in subset]
            matches = match_boxes(ground_truth, predictions, scores)
            return {
                "gt": len(ground_truth),
                "predictions": len(predictions),
                "tp": len(matches),
                "ious": [iou for _, _, iou in matches],
            }

        row = score_subset(qualifying_vehicles(labels))
        row["frame"] = frame_id
        rows.append(row)
        secondary_all.append(score_subset(all_vehicles(labels)))
        secondary_rear.append(
            score_subset([label for label in qualifying_vehicles(labels) if is_rear_facing(label)])
        )

        if out_dir is not None and len(saved) < save_examples and row["tp"] < row["gt"]:
            overlay = draw_vehicles(frame, predictions, scores)
            for label in qualifying_vehicles(labels):
                x1, y1, x2, y2 = (int(round(v)) for v in label["box"])
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)
            path = Path(out_dir) / f"kitti_vehicle_{frame_id}.jpg"
            cv2.imwrite(str(path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved.append(str(path))

    report = {
        "dataset": "KITTI object detection, training split (image_2 + label_2)",
        "licence": "CC BY-NC-SA 3.0",
        "protocol": {
            "classes": list(VEHICLE_CLASSES),
            "min_ground_truth_width_px": MIN_GT_WIDTH_PX,
            "min_ground_truth_height_px": MIN_GT_HEIGHT_PX,
            "max_truncation": MAX_TRUNCATION,
            "match_iou": MATCH_IOU,
            "dont_care_ignored": True,
            "rear_facing_yaw_center_deg": 90.0,
            "rear_facing_max_yaw_deviation_deg": REAR_FACING_MAX_YAW_DEG,
        },
        "primary": summarise(rows, runtimes_ms),
        "all_vehicles": summarise(secondary_all, runtimes_ms),
        "rear_facing_only": summarise(secondary_rear, runtimes_ms),
        "score_threshold": score_threshold,
        "examples": saved,
    }
    return report


def evaluate_empty_frames(
    images_dir: Path, labels_dir: Path, frame_list: Path,
    score_threshold: float = SCORE_THRESHOLD,
) -> dict:
    """False-positive rate on KITTI frames that contain no vehicle label at all."""
    frame_ids = [line.strip() for line in Path(frame_list).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict] = []
    runtimes_ms: list[float] = []
    for frame_id in frame_ids:
        frame = cv2.imread(str(Path(images_dir) / f"{frame_id}.png"))
        if frame is None:
            raise ValueError(f"cannot read {frame_id}")
        labels = parse_kitti_labels(Path(labels_dir) / f"{frame_id}.txt")
        ignored = dont_care_boxes(labels)
        start = time.perf_counter()
        detection = detect_vehicle_edges(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            horizon_row=KITTI_PRINCIPAL_Y,
            camera_height_m=KITTI_CAMERA_HEIGHT_M,
            vehicle_width_m=VEHICLE_WIDTH_M,
            bottom_tolerance_frac=BOTTOM_TOLERANCE_FRAC,
            score_threshold=score_threshold,
        )
        runtimes_ms.append((time.perf_counter() - start) * 1000.0)
        predictions = [box for box in detection.boxes if not any(centre_inside(box, region) for region in ignored)]
        rows.append({"gt": 0, "predictions": len(predictions), "tp": 0, "ious": []})
    summary = summarise(rows, runtimes_ms)
    summary["frames_with_no_detection"] = sum(1 for row in rows if row["predictions"] == 0)
    return summary


# ---------------------------------------------------------------------------
# Lane part
# ---------------------------------------------------------------------------


def ego_lane_boundaries(mask: np.ndarray, row_range=LANE_ROW_RANGE) -> dict[int, tuple[int, int]]:
    """Leftmost and rightmost ego-lane pixel for each sampled row."""
    height = mask.shape[0]
    start = int(round(row_range[0] * height))
    end = int(round(row_range[1] * height))
    boundaries: dict[int, tuple[int, int]] = {}
    for row in range(start, end):
        columns = np.flatnonzero(mask[row])
        if columns.size < 2:
            continue
        boundaries[row] = (int(columns[0]), int(columns[-1]))
    return boundaries


def line_x_at_row(line: tuple[int, int, int, int], row: float) -> float:
    """x of a fitted ``(x_bottom, y_bottom, x_top, y_top)`` line at ``row``."""
    x_bottom, y_bottom, x_top, y_top = (float(v) for v in line)
    if y_bottom == y_top:
        return x_bottom
    return x_bottom + (row - y_bottom) * (x_top - x_bottom) / (y_top - y_bottom)


def evaluate_lanes(road_dir: Path, out_dir: Path | None = None, save_examples: int = 0) -> dict:
    """Compare fitted lane lines with the KITTI Road ego-lane masks."""
    image_dir = Path(road_dir) / "image_2"
    mask_dir = Path(road_dir) / "gt_image_2"
    images = sorted(image_dir.glob("*_*.png"))
    rows: list[dict] = []
    runtimes_ms: list[float] = []
    errors: list[float] = []
    signed_errors: list[float] = []
    rows_within = 0
    rows_total = 0
    saved: list[str] = []

    for image_path in images:
        prefix, index = image_path.stem.split("_")
        mask_path = mask_dir / f"{prefix}_lane_{index}.png"
        if not mask_path.exists():
            continue
        frame = cv2.imread(str(image_path))
        gt = cv2.imread(str(mask_path))
        if frame is None or gt is None:
            continue
        ego_lane = np.all(gt == np.array(EGO_LANE_COLOUR_BGR, dtype=np.uint8), axis=2).astype(np.uint8) * 255
        boundaries = ego_lane_boundaries(ego_lane)

        start = time.perf_counter()
        detection = detect_lanes(frame)
        runtimes_ms.append((time.perf_counter() - start) * 1000.0)

        row_errors: list[float] = []
        if detection.left_line is not None and detection.right_line is not None and boundaries:
            for row, (left_x, right_x) in boundaries.items():
                left_error = line_x_at_row(detection.left_line, row) - left_x
                right_error = line_x_at_row(detection.right_line, row) - right_x
                for error in (left_error, right_error):
                    row_errors.append(abs(error))
                    signed_errors.append(error)
                    rows_total += 1
                    rows_within += abs(error) <= LANE_TOLERANCE_PX
            errors.extend(row_errors)

        rows.append(
            {
                "frame": image_path.stem,
                "both_detected": bool(detection.left_line is not None and detection.right_line is not None),
                "sampled_rows": len(boundaries),
                "mean_abs_error_px": float(np.mean(row_errors)) if row_errors else None,
            }
        )

        if out_dir is not None and len(saved) < save_examples:
            overlay = draw_lanes(frame, (detection.left_line, detection.right_line))
            tint = overlay.copy()
            tint[ego_lane > 0] = (0.5 * tint[ego_lane > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            path = Path(out_dir) / f"kitti_lane_{image_path.stem}.jpg"
            cv2.imwrite(str(path), tint, [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved.append(str(path))

    detected = sum(1 for row in rows if row["both_detected"])
    return {
        "dataset": "KITTI Road, training split (image_2 + ego-lane masks)",
        "licence": "CC BY-NC-SA 3.0",
        "protocol": {
            "rows_as_fraction_of_height": list(LANE_ROW_RANGE),
            "tolerance_px": LANE_TOLERANCE_PX,
            "reference": "leftmost and rightmost ego-lane pixel of the published mask",
        },
        "frames": len(rows),
        "both_boundaries_detected": detected,
        "both_boundaries_detected_rate": (detected / len(rows)) if rows else None,
        "mean_abs_error_px": float(np.mean(errors)) if errors else None,
        "median_abs_error_px": float(np.median(errors)) if errors else None,
        "p95_abs_error_px": float(np.percentile(errors, 95)) if errors else None,
        "signed_bias_px": float(np.mean(signed_errors)) if signed_errors else None,
        "rows_within_tolerance_rate": (rows_within / rows_total) if rows_total else None,
        "sampled_rows": rows_total,
        "runtime_mean_ms": float(np.mean(runtimes_ms)) if runtimes_ms else None,
        "runtime_p95_ms": float(np.percentile(runtimes_ms, 95)) if runtimes_ms else None,
        "examples": saved,
    }


# ---------------------------------------------------------------------------
# Learned baseline: HOG + linear SVM
# ---------------------------------------------------------------------------


def load_labelled_frames(
    images_dir: Path, labels_dir: Path, frame_list: Path
) -> tuple[list[np.ndarray], list[list[dict]]]:
    """Read the frames of ``frame_list`` and their KITTI labels."""
    frame_ids = [
        line.strip()
        for line in Path(frame_list).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    frames: list[np.ndarray] = []
    labels: list[list[dict]] = []
    for frame_id in frame_ids:
        frame = cv2.imread(str(Path(images_dir) / f"{frame_id}.png"))
        if frame is None:
            raise ValueError(f"cannot read KITTI frame {frame_id}")
        frames.append(frame)
        labels.append(parse_kitti_labels(Path(labels_dir) / f"{frame_id}.txt"))
    return frames, labels


def train_hog_detector(
    images_dir: Path,
    labels_dir: Path,
    train_list: Path,
    negatives_per_frame: int = 8,
    hard_negative_rounds: int = 1,
    seed: int = 7,
):
    """Train the HOG + linear SVM baseline on the training frame list.

    One round of hard-negative mining: windows that the first model scores highly
    on the training frames, and that overlap no vehicle by more than 0.3 IoU, are
    added as negatives and the model is retrained. The training frames are
    disjoint from the dev and evaluation lists, so no evaluation frame influences
    the weights.
    """
    rng = np.random.default_rng(seed)
    frames, labels = load_labelled_frames(images_dir, labels_dir, train_list)
    features, targets = build_training_set(
        frames, labels, rng, negatives_per_frame=negatives_per_frame
    )
    svm = train_linear_svm(features, targets)

    stats = {
        "training_frames": len(frames),
        "positives": int((targets == 1).sum()),
        "negatives": int((targets == -1).sum()),
        "hard_negatives": 0,
        "hard_negative_rounds": hard_negative_rounds,
    }

    for _ in range(hard_negative_rounds):
        extra_features: list[np.ndarray] = []
        for frame, frame_labels in zip(frames, labels):
            vehicles = [
                label
                for label in frame_labels
                if label["type"] in VEHICLE_CLASSES and label["truncation"] <= 0.4
            ]
            boxes, scores = hog_detect(frame, svm, threshold=HOG_MINING_THRESHOLD)
            taken = 0
            for box, score in zip(boxes, scores):
                if taken >= HOG_HARD_NEGATIVES_PER_FRAME:
                    break
                if any(box_iou(box, label["box"]) > 0.3 for label in vehicles):
                    continue
                crop = crop_box(frame, box)
                if crop is None:
                    continue
                extra_features.append(hog_features(crop))
                taken += 1
        if not extra_features:
            break
        stats["hard_negatives"] += len(extra_features)
        features = np.vstack([features, np.vstack(extra_features)])
        targets = np.concatenate(
            [targets, -np.ones(len(extra_features), dtype=np.float32)]
        )
        svm = train_linear_svm(features, targets)

    stats["training_samples"] = int(features.shape[0])
    return svm, stats


def evaluate_hog(
    images_dir: Path,
    labels_dir: Path,
    frame_list: Path,
    svm,
    threshold: float,
    out_dir: Path | None = None,
    save_examples: int = 0,
) -> dict:
    """Evaluate the HOG baseline with the protocol the handcrafted stage uses."""
    frames, labels_per_frame = load_labelled_frames(images_dir, labels_dir, frame_list)
    rows: list[dict] = []
    runtimes_ms: list[float] = []
    saved: list[str] = []

    for frame, labels in zip(frames, labels_per_frame):
        ignored = dont_care_boxes(labels)
        start = time.perf_counter()
        boxes, scores = hog_detect(frame, svm, threshold=threshold)
        runtimes_ms.append((time.perf_counter() - start) * 1000.0)

        pairs = [
            (box, score)
            for box, score in zip(boxes, scores)
            if not any(centre_inside(box, region) for region in ignored)
        ]
        keep = [box for box, _ in pairs]
        kept_scores = [score for _, score in pairs]

        ground_truth = [label["box"] for label in qualifying_vehicles(labels)]
        matches = match_boxes(ground_truth, keep, kept_scores)
        rows.append(
            {
                "gt": len(ground_truth),
                "predictions": len(keep),
                "tp": len(matches),
                "ious": [iou for _, _, iou in matches],
            }
        )

        if out_dir is not None and len(saved) < save_examples and len(matches) < len(ground_truth):
            overlay = hog_draw_boxes(frame, keep, kept_scores)
            for label in qualifying_vehicles(labels):
                x1, y1, x2, y2 = (int(round(v)) for v in label["box"])
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)
            path = Path(out_dir) / f"kitti_hog_{len(saved):02d}.jpg"
            cv2.imwrite(str(path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved.append(str(path))

    summary = summarise(rows, runtimes_ms)
    summary["threshold"] = threshold
    summary["examples"] = saved
    return summary


def select_hog_threshold(
    images_dir: Path,
    labels_dir: Path,
    dev_list: Path,
    svm,
    candidates=HOG_THRESHOLD_CANDIDATES,
) -> dict:
    """Choose the SVM decision threshold on the dev frames by F1.

    Window scores are computed once per dev frame and then thresholded, so the
    sweep costs one scan per frame rather than one per candidate threshold.
    """
    frames, labels_per_frame = load_labelled_frames(images_dir, labels_dir, dev_list)
    scored: list[tuple[list, np.ndarray, list[dict], list[dict]]] = []
    for frame, labels in zip(frames, labels_per_frame):
        boxes, scores = sliding_window_scores(frame, svm)
        scored.append((boxes, scores, labels, dont_care_boxes(labels)))

    table = []
    best = None
    for threshold in candidates:
        ground_truth = 0
        predictions = 0
        true_positives = 0
        for boxes, scores, labels, ignored in scored:
            keep, kept_scores = detect_from_scores(boxes, scores, threshold)
            pairs = [
                (box, score)
                for box, score in zip(keep, kept_scores)
                if not any(centre_inside(box, region) for region in ignored)
            ]
            keep = [box for box, _ in pairs]
            kept_scores = [score for _, score in pairs]
            gt = [label["box"] for label in qualifying_vehicles(labels)]
            matches = match_boxes(gt, keep, kept_scores)
            ground_truth += len(gt)
            predictions += len(keep)
            true_positives += len(matches)
        precision = (true_positives / predictions) if predictions else None
        recall = (true_positives / ground_truth) if ground_truth else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        row = {
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "predictions": predictions,
            "ground_truth": ground_truth,
            "true_positives": true_positives,
        }
        table.append(row)
        if f1 is not None and (best is None or f1 > best["f1"]):
            best = row
    if best is None:
        best = {"threshold": candidates[0], "f1": None}
    return {
        "selected_threshold": best["threshold"],
        "dev_frames": len(frames),
        "sweep": table,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-footage evaluation of the lane and vehicle-edge detectors on KITTI.")
    parser.add_argument("--part", choices=("vehicles", "lanes", "hog", "both", "all"), default="vehicles")
    parser.add_argument("--images-dir", default="data/input/kitti/object/training/image_2")
    parser.add_argument("--labels-dir", default="data/input/kitti/object/training/label_2")
    parser.add_argument("--frame-list", default=str(VEHICLE_FRAME_LIST))
    parser.add_argument("--empty-frame-list", default=str(EMPTY_FRAME_LIST))
    parser.add_argument("--dev-frame-list", default=str(DEV_FRAME_LIST))
    parser.add_argument("--hog-train-list", default=str(HOG_TRAIN_FRAME_LIST))
    parser.add_argument("--road-dir", default="data/input/kitti/road/training")
    parser.add_argument("--report-path", default=str(PROJECT_ROOT / "docs" / "results" / "kitti_road_report.json"))
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    parser.add_argument("--examples", type=int, default=0, help="derived overlay figures to save")
    parser.add_argument("--vehicle-threshold", type=float, default=None,
                        help="override the vehicle score threshold; default selects it on KITTI dev frames")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report_path = Path(args.report_path)
    report: dict = {}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}

    out_dir = Path(args.out_dir) if args.examples > 0 else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.part in ("vehicles", "both", "all"):
        if args.vehicle_threshold is None:
            threshold_selection = select_vehicle_threshold(
                Path(args.images_dir), Path(args.labels_dir), Path(args.dev_frame_list)
            )
            vehicle_threshold = float(threshold_selection["selected_threshold"])
            report["vehicles_threshold_selection"] = threshold_selection
        else:
            vehicle_threshold = float(args.vehicle_threshold)
        report["vehicles_threshold"] = vehicle_threshold
        report["vehicles"] = evaluate_vehicles(
            Path(args.images_dir), Path(args.labels_dir), Path(args.frame_list),
            out_dir=out_dir, save_examples=args.examples,
            score_threshold=vehicle_threshold,
        )
        empty_path = Path(args.empty_frame_list)
        if empty_path.exists():
            report["vehicles_empty"] = evaluate_empty_frames(
                Path(args.images_dir), Path(args.labels_dir), empty_path,
                score_threshold=vehicle_threshold,
            )
    if args.part in ("hog", "both", "all"):
        svm, training_stats = train_hog_detector(
            Path(args.images_dir), Path(args.labels_dir), Path(args.hog_train_list)
        )
        selection = select_hog_threshold(
            Path(args.images_dir), Path(args.labels_dir), Path(args.dev_frame_list), svm
        )
        threshold = selection["selected_threshold"]
        report["hog_vehicles"] = evaluate_hog(
            Path(args.images_dir),
            Path(args.labels_dir),
            Path(args.frame_list),
            svm,
            threshold,
            out_dir=out_dir,
            save_examples=args.examples,
        )
        empty_path = Path(args.empty_frame_list)
        if empty_path.exists():
            report["hog_vehicles_empty"] = evaluate_hog(
                Path(args.images_dir), Path(args.labels_dir), empty_path, svm, threshold
            )
        report["hog_training"] = training_stats
        report["hog_threshold_selection"] = selection
    if args.part in ("lanes", "both", "all"):
        report["lanes"] = evaluate_lanes(Path(args.road_dir), out_dir=out_dir, save_examples=args.examples)

    report["command"] = "python scripts/evaluate_kitti_road.py " + " ".join(sys.argv[1:] if argv is None else argv)
    report["opencv_version"] = cv2.__version__
    report["numpy_version"] = np.__version__

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key in (
                    "vehicles",
                    "vehicles_empty",
                    "hog_vehicles",
                    "hog_vehicles_empty",
                    "lanes",
                )
            },
            indent=2,
        )
    )
    print(f"\nreport written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

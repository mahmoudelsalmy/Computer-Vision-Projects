"""Synthetic ground-truth benchmark for the vehicle-edge detector.

The scenes are rendered, not filmed, so every vehicle's true image box is known
exactly. Rendering reuses the camera model and the road/markings renderer of the
lane benchmark (``scripts/benchmark.py``), then places vehicles on the road
plane as boxes of known width, height and length.

Camera model (pinhole, no lens distortion, no pitch, no roll):

    u = cx + f * X / Z
    v = cy + f * (H - Y) / Z

``X`` is lateral distance from the camera axis, ``Y`` height above the road,
``Z`` distance ahead, ``H`` the camera height and ``f`` the focal length. A
vehicle rear face at range ``Z`` with half width ``W/2`` and height ``Vh``
therefore projects to an axis-aligned rectangle of width ``f * W / Z`` and
height ``f * Vh / Z``; that rectangle is the ground-truth box. The camera sits at
1.4 m and the rendered vehicles are 1.5 m tall, so the roof is never visible and
the silhouette of a box is exactly its rear face.

What is measured per frame: whether each ground-truth vehicle is matched by a
detected box at IoU >= 0.5, the IoU of the match, the centre offset in pixels and
the box-width error in percent. Runs are reported separately because they probe
different things:

- ``mixed``: 0-3 vehicles, 8-30 m ahead. The headline precision/recall run, also
  broken down by range.
- ``empty``: lane scenes with no vehicles at all. Every detected box here is a
  false positive.
- ``near``: one vehicle, 8-14 m ahead, the range at which the pipeline is most
  useful.
- ``two``: exactly two vehicles at different ranges, which stresses peak pairing
  and suppression.
- ``clutter``: no vehicles, but lane scenes with the opaque patch the lane
  benchmark uses, which is a strong horizontal-edge distractor.

Usage:
    python scripts/benchmark_vehicles.py --frames 200 --seed 20261220 \
        --report-path docs/results/vehicle_benchmark_report.json --examples 3

Nothing here is a real-road measurement. The report and the README say so.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import benchmark  # noqa: E402  (path set up above)
from vehicle_edges import (  # noqa: E402
    HEIGHT_WIDTH_RATIO,
    SCORE_THRESHOLD,
    box_iou,
    detect_vehicle_edges,
)

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

IMAGE_WIDTH = benchmark.IMAGE_WIDTH
IMAGE_HEIGHT = benchmark.IMAGE_HEIGHT
FOCAL_PX = benchmark.FOCAL_PX
CAMERA_HEIGHT_M = benchmark.CAMERA_HEIGHT_M
PRINCIPAL_X = benchmark.PRINCIPAL_X
HORIZON_Y = benchmark.HORIZON_Y

VEHICLE_WIDTH_M = 1.8
VEHICLE_HEIGHT_M = 1.5
VEHICLE_LENGTH_M = 4.2

# Vehicle appearance. A vehicle is either clearly darker or clearly lighter
# than the asphalt, which is what the detector's contrast term can see.
DARK_BODY_RANGE = (25, 75)
LIGHT_BODY_RANGE = (150, 210)
DARK_VEHICLE_PROBABILITY = 0.6

# Evaluation.
MATCH_IOU = 0.5
RANGE_BINS_M = ((8.0, 14.0), (14.0, 20.0), (20.0, 26.0), (26.0, 30.0))

DEFAULT_SEED = 20261220
DEFAULT_FRAMES = 200

RUNS = ("mixed", "empty", "near", "two", "clutter")
RUN_SEED_OFFSET = {"mixed": 0, "empty": 11, "near": 22, "two": 33, "clutter": 44}


# ---------------------------------------------------------------------------
# Projection and rendering
# ---------------------------------------------------------------------------


def project_point(x_m: float, y_m: float, z_m: float) -> tuple[float, float]:
    """Project a 3-D point (metres) to pixel coordinates."""
    u = PRINCIPAL_X + FOCAL_PX * x_m / z_m
    v = HORIZON_Y + FOCAL_PX * (CAMERA_HEIGHT_M - y_m) / z_m
    return u, v


@dataclass
class Vehicle:
    """One vehicle on the road plane."""

    lateral_m: float
    range_m: float
    body_tone: int
    width_m: float = VEHICLE_WIDTH_M
    height_m: float = VEHICLE_HEIGHT_M
    length_m: float = VEHICLE_LENGTH_M


def vehicle_box(vehicle: Vehicle) -> tuple[int, int, int, int]:
    """Ground-truth image box of a vehicle, clipped to the frame.

    The camera is lower than the vehicle, so the silhouette is the rear face:
    the rectangle spanned by the four rear-face corners.
    """
    half_width = vehicle.width_m / 2.0
    near_left = project_point(vehicle.lateral_m - half_width, 0.0, vehicle.range_m)
    near_right = project_point(vehicle.lateral_m + half_width, 0.0, vehicle.range_m)
    top_left = project_point(vehicle.lateral_m - half_width, vehicle.height_m, vehicle.range_m)
    top_right = project_point(vehicle.lateral_m + half_width, vehicle.height_m, vehicle.range_m)
    xs = [near_left[0], near_right[0], top_left[0], top_right[0]]
    ys = [near_left[1], near_right[1], top_left[1], top_right[1]]
    x1 = int(max(0, min(IMAGE_WIDTH - 1, math.floor(min(xs)))))
    x2 = int(max(0, min(IMAGE_WIDTH - 1, math.ceil(max(xs)))))
    y1 = int(max(0, min(IMAGE_HEIGHT - 1, math.floor(min(ys)))))
    y2 = int(max(0, min(IMAGE_HEIGHT - 1, math.ceil(max(ys)))))
    return x1, y1, x2, y2


def _rear_face(vehicle: Vehicle, inset: float = 0.0) -> np.ndarray:
    half_width = vehicle.width_m / 2.0 - inset
    points = [
        project_point(vehicle.lateral_m - half_width, inset, vehicle.range_m),
        project_point(vehicle.lateral_m + half_width, inset, vehicle.range_m),
        project_point(vehicle.lateral_m + half_width, vehicle.height_m - inset, vehicle.range_m),
        project_point(vehicle.lateral_m - half_width, vehicle.height_m - inset, vehicle.range_m),
    ]
    return np.round(np.array(points, dtype=np.float32)).astype(np.int32)


def render_vehicle(frame: np.ndarray, vehicle: Vehicle) -> np.ndarray:
    """Draw one vehicle and its contact shadow on ``frame`` in place."""
    tone = int(np.clip(vehicle.body_tone, 0, 255))

    # Contact shadow: a dark band on the road just behind the rear face.
    shadow_near = max(1.0, vehicle.range_m - 0.8)
    shadow_far = vehicle.range_m + 0.2
    shadow_half = vehicle.width_m / 2.0 + 0.15
    shadow = np.round(
        np.array(
            [
                project_point(vehicle.lateral_m - shadow_half, 0.0, shadow_near),
                project_point(vehicle.lateral_m + shadow_half, 0.0, shadow_near),
                project_point(vehicle.lateral_m + shadow_half, 0.0, shadow_far),
                project_point(vehicle.lateral_m - shadow_half, 0.0, shadow_far),
            ],
            dtype=np.float32,
        )
    ).astype(np.int32)
    cv2.fillPoly(frame, [shadow], (18, 18, 18))

    # Body, then the bumper, rear window and number plate that give a rear view
    # its horizontal edges.
    cv2.fillPoly(frame, [_rear_face(vehicle)], (tone, tone, tone))
    bumper_tone = int(np.clip(tone * 0.55, 0, 255))
    bumper_poly = np.round(
        np.array(
            [
                project_point(vehicle.lateral_m - vehicle.width_m / 2.0, 0.0, vehicle.range_m),
                project_point(vehicle.lateral_m + vehicle.width_m / 2.0, 0.0, vehicle.range_m),
                project_point(
                    vehicle.lateral_m + vehicle.width_m / 2.0, 0.18 * vehicle.height_m, vehicle.range_m
                ),
                project_point(
                    vehicle.lateral_m - vehicle.width_m / 2.0, 0.18 * vehicle.height_m, vehicle.range_m
                ),
            ],
            dtype=np.float32,
        )
    ).astype(np.int32)
    cv2.fillPoly(frame, [bumper_poly], (bumper_tone, bumper_tone, bumper_tone))

    window_tone = int(np.clip(tone * 0.35, 0, 255))
    window_poly = np.round(
        np.array(
            [
                project_point(
                    vehicle.lateral_m - 0.6 * vehicle.width_m / 2.0, 0.45 * vehicle.height_m, vehicle.range_m
                ),
                project_point(
                    vehicle.lateral_m + 0.6 * vehicle.width_m / 2.0, 0.45 * vehicle.height_m, vehicle.range_m
                ),
                project_point(
                    vehicle.lateral_m + 0.6 * vehicle.width_m / 2.0, 0.88 * vehicle.height_m, vehicle.range_m
                ),
                project_point(
                    vehicle.lateral_m - 0.6 * vehicle.width_m / 2.0, 0.88 * vehicle.height_m, vehicle.range_m
                ),
            ],
            dtype=np.float32,
        )
    ).astype(np.int32)
    cv2.fillPoly(frame, [window_poly], (window_tone, window_tone, window_tone))

    plate_tone = 225
    plate_poly = np.round(
        np.array(
            [
                project_point(
                    vehicle.lateral_m - 0.16 * vehicle.width_m / 2.0, 0.22 * vehicle.height_m, vehicle.range_m
                ),
                project_point(
                    vehicle.lateral_m + 0.16 * vehicle.width_m / 2.0, 0.22 * vehicle.height_m, vehicle.range_m
                ),
                project_point(
                    vehicle.lateral_m + 0.16 * vehicle.width_m / 2.0, 0.30 * vehicle.height_m, vehicle.range_m
                ),
                project_point(
                    vehicle.lateral_m - 0.16 * vehicle.width_m / 2.0, 0.30 * vehicle.height_m, vehicle.range_m
                ),
            ],
            dtype=np.float32,
        )
    ).astype(np.int32)
    cv2.fillPoly(frame, [plate_poly], (plate_tone, plate_tone, plate_tone))
    return frame


def sample_vehicle(
    rng: np.random.Generator,
    range_bounds: tuple[float, float],
    lateral_bounds: tuple[float, float],
) -> Vehicle:
    """Draw one random vehicle inside the given range and lateral bounds."""
    if rng.random() < DARK_VEHICLE_PROBABILITY:
        tone = int(rng.integers(*DARK_BODY_RANGE))
    else:
        tone = int(rng.integers(*LIGHT_BODY_RANGE))
    return Vehicle(
        lateral_m=float(rng.uniform(*lateral_bounds)),
        range_m=float(rng.uniform(*range_bounds)),
        body_tone=tone,
    )


@dataclass
class TrafficScene:
    """A lane scene plus the vehicles standing on it."""

    lane: benchmark.Scene
    vehicles: list[Vehicle] = field(default_factory=list)

    @property
    def boxes(self) -> list[tuple[int, int, int, int]]:
        return [vehicle_box(vehicle) for vehicle in self.vehicles]


def sample_traffic_scene(
    rng: np.random.Generator,
    run: str,
    dash_rate: float = 0.5,
) -> TrafficScene:
    """Draw one scene for the named run."""
    occlusion_rate = 0.5 if run == "clutter" else 0.25
    lane = benchmark.sample_scene(rng, dash_rate, occlusion_rate)

    if run in ("empty", "clutter"):
        return TrafficScene(lane=lane, vehicles=[])

    if run == "near":
        count = 1
        ranges = (8.0, 14.0)
        lateral = (-2.2, 2.2)
    elif run == "two":
        count = 2
        ranges = (10.0, 25.0)
        lateral = (-2.4, 2.4)
    else:
        count = int(rng.integers(0, 4))
        ranges = (8.0, 30.0)
        lateral = (-3.2, 3.2)

    vehicles: list[Vehicle] = []
    attempts = 0
    while len(vehicles) < count and attempts < 60:
        attempts += 1
        candidate = sample_vehicle(rng, ranges, lateral)
        candidate_box = vehicle_box(candidate)
        if candidate_box[2] - candidate_box[0] < 10:
            continue
        if any(box_iou(candidate_box, existing) > 0.1 for existing in (vehicle_box(v) for v in vehicles)):
            continue
        vehicles.append(candidate)
    return TrafficScene(lane=lane, vehicles=vehicles)


def render_traffic_scene(rng: np.random.Generator, scene: TrafficScene) -> np.ndarray:
    """Render road, lane markings, vehicles, then exposure and sensor noise."""
    frame = benchmark.render_road(rng, scene.lane)
    frame = benchmark.render_markings(frame, scene.lane)
    for vehicle in sorted(scene.vehicles, key=lambda item: -item.range_m):
        frame = render_vehicle(frame, vehicle)
    frame = benchmark.render_occlusion(frame, rng, scene.lane)
    frame = frame.astype(np.float32) * scene.lane.light_scale + scene.lane.light_offset
    frame += rng.normal(0.0, scene.lane.noise_sigma, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def match_detections(
    ground_truth: list[tuple[int, int, int, int]],
    predictions: list[tuple[int, int, int, int]],
    scores: list[float],
    iou_threshold: float = MATCH_IOU,
) -> list[tuple[int, int, float]]:
    """Greedy score-ordered matching of predictions to ground-truth boxes.

    Returns ``(gt_index, prediction_index, iou)`` for each match. Each ground
    truth and each prediction is used at most once.
    """
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1] if scores else []
    used_ground_truth: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for prediction_index in order:
        prediction = predictions[int(prediction_index)]
        best: tuple[int, float] | None = None
        for gt_index, gt_box in enumerate(ground_truth):
            if gt_index in used_ground_truth:
                continue
            iou = box_iou(gt_box, prediction)
            if iou >= iou_threshold and (best is None or iou > best[1]):
                best = (gt_index, iou)
        if best is not None:
            used_ground_truth.add(best[0])
            matches.append((best[0], int(prediction_index), best[1]))
    return matches


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarise_run(rows: list[dict], runtimes_ms: list[float], run: str, frames: int, seed: int) -> dict:
    """Aggregate per-frame rows of one run into the reported metrics."""
    gt_total = sum(row["ground_truth_count"] for row in rows)
    predictions = sum(row["prediction_count"] for row in rows)
    true_positives = sum(row["true_positives"] for row in rows)
    false_positives = predictions - true_positives
    false_negatives = gt_total - true_positives

    precisions = [row["precision"] for row in rows if row["prediction_count"] > 0]
    recalls = [row["recall"] for row in rows if row["ground_truth_count"] > 0]
    ious = [iou for row in rows for iou in row["matched_ious"]]
    centre_errors = [error for row in rows for error in row["centre_errors_px"]]
    width_errors = [error for row in rows for error in row["width_errors_pct"]]

    bins: dict[str, dict] = {}
    for low, high in RANGE_BINS_M:
        label = f"{int(low)}-{int(high)} m"
        in_bin = sum(row["range_bin_counts"].get(label, 0) for row in rows)
        matched_in_bin = sum(row["range_bin_matches"].get(label, 0) for row in rows)
        bins[label] = {
            "vehicles": in_bin,
            "matched": matched_in_bin,
            "recall": (matched_in_bin / in_bin) if in_bin else None,
        }

    precision = (true_positives / predictions) if predictions else None
    recall = (true_positives / gt_total) if gt_total else None
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "run": run,
        "frames": frames,
        "seed": seed,
        "vehicles": gt_total,
        "vehicles_per_frame": gt_total / frames if frames else None,
        "predictions": predictions,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_frame_precision": float(np.mean(precisions)) if precisions else None,
        "mean_frame_recall": float(np.mean(recalls)) if recalls else None,
        "false_positives_per_frame": false_positives / frames if frames else None,
        "match_iou": MATCH_IOU,
        "mean_matched_iou": float(np.mean(ious)) if ious else None,
        "median_matched_iou": float(np.median(ious)) if ious else None,
        "centre_error_mean_px": float(np.mean(centre_errors)) if centre_errors else None,
        "centre_error_median_px": float(np.median(centre_errors)) if centre_errors else None,
        "width_error_mean_pct": float(np.mean(width_errors)) if width_errors else None,
        "width_error_median_pct": float(np.median(width_errors)) if width_errors else None,
        "recall_by_range": bins,
        "runtime_mean_ms": float(np.mean(runtimes_ms)) if runtimes_ms else None,
        "runtime_p95_ms": _percentile(runtimes_ms, 95),
    }


def range_bin_label(range_m: float) -> str | None:
    for low, high in RANGE_BINS_M:
        if low <= range_m < high:
            return f"{int(low)}-{int(high)} m"
    return None


def run_benchmark(
    frames: int,
    seed: int,
    runs: tuple[str, ...] = RUNS,
    example_count: int = 0,
    out_dir: Path | None = None,
) -> dict:
    """Run every requested benchmark run and return the report."""
    summaries: dict[str, dict] = {}
    saved_examples: list[str] = []
    jpeg_options = [cv2.IMWRITE_JPEG_QUALITY, 90]
    if out_dir is not None and example_count > 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    for run in runs:
        rng = np.random.default_rng(seed + RUN_SEED_OFFSET.get(run, 0))
        rows: list[dict] = []
        runtimes_ms: list[float] = []

        for index in range(frames):
            scene = sample_traffic_scene(rng, run)
            frame = render_traffic_scene(rng, scene)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            start = time.perf_counter()
            detection = detect_vehicle_edges(gray)
            runtimes_ms.append((time.perf_counter() - start) * 1000.0)

            ground_truth = scene.boxes
            matches = match_detections(ground_truth, detection.boxes, detection.scores)
            matched_predictions = {prediction for _, prediction, _ in matches}
            matched_ground_truth = {gt for gt, _, _ in matches}

            row = {
                "frame": index,
                "ground_truth_count": len(ground_truth),
                "prediction_count": len(detection.boxes),
                "true_positives": len(matches),
                "precision": (len(matches) / len(detection.boxes)) if detection.boxes else 1.0,
                "recall": (len(matches) / len(ground_truth)) if ground_truth else 1.0,
                "matched_ious": [iou for _, _, iou in matches],
                "centre_errors_px": [],
                "width_errors_pct": [],
                "range_bin_counts": {},
                "range_bin_matches": {},
            }

            for gt_index, vehicle in enumerate(scene.vehicles):
                label = range_bin_label(vehicle.range_m)
                if label is None:
                    continue
                row["range_bin_counts"][label] = row["range_bin_counts"].get(label, 0) + 1
                if gt_index in matched_ground_truth:
                    row["range_bin_matches"][label] = row["range_bin_matches"].get(label, 0) + 1

            for gt_index, prediction_index, _ in matches:
                gt_box = ground_truth[gt_index]
                prediction = detection.boxes[prediction_index]
                gt_centre_x = (gt_box[0] + gt_box[2]) / 2.0
                gt_centre_y = (gt_box[1] + gt_box[3]) / 2.0
                prediction_centre_x = (prediction[0] + prediction[2]) / 2.0
                prediction_centre_y = (prediction[1] + prediction[3]) / 2.0
                row["centre_errors_px"].append(
                    float(math.hypot(prediction_centre_x - gt_centre_x, prediction_centre_y - gt_centre_y))
                )
                gt_width = max(1, gt_box[2] - gt_box[0])
                prediction_width = max(1, prediction[2] - prediction[0])
                row["width_errors_pct"].append(100.0 * (prediction_width - gt_width) / gt_width)
            rows.append(row)

            if out_dir is not None and len(saved_examples) < example_count and scene.vehicles:
                unmatched = len(ground_truth) - len(matches)
                # One hit per run, plus the first miss in the mixed run: the
                # figures should show what works and what does not.
                is_hit = unmatched == 0 and len(matches) > 0
                is_first_miss = unmatched > 0 and not any("miss" in name for name in saved_examples)
                first_hit = is_hit and not any(run in name and "hit" in name for name in saved_examples)
                if first_hit or is_first_miss:
                    overlay = frame.copy()
                    for gt_box in ground_truth:
                        cv2.rectangle(overlay, (gt_box[0], gt_box[1]), (gt_box[2], gt_box[3]), (255, 0, 0), 2)
                    overlay = _draw_boxes(overlay, detection.boxes, detection.scores)
                    suffix = "miss" if unmatched else "hit"
                    stem = f"vehicles_{run}_{suffix}_{index:03d}"
                    cv2.imwrite(str(out_dir / f"{stem}_input.jpg"), frame, jpeg_options)
                    cv2.imwrite(str(out_dir / f"{stem}_overlay.jpg"), overlay, jpeg_options)
                    saved_examples.append(stem)

        summaries[run] = summarise_run(rows, runtimes_ms, run, frames, seed)

    return {"runs": summaries, "saved_examples": saved_examples}


def _draw_boxes(frame: np.ndarray, boxes, scores) -> np.ndarray:
    from vehicle_edges import draw_vehicles

    return draw_vehicles(frame, boxes, scores)


def format_report(report: dict) -> str:
    """Render the per-run summary as a plain-text table for the terminal."""

    def fmt(value, digits=3):
        return "n/a" if value is None else f"{value:.{digits}f}"

    lines = [f"{'run':10s}{'frames':>7s}{'vehicles':>9s}{'preds':>7s}{'TP':>5s}{'FP':>5s}{'FN':>5s}"
             f"{'precision':>11s}{'recall':>9s}{'F1':>7s}{'mean IoU':>10s}{'ms/frame':>10s}"]
    lines.append("-" * len(lines[0]))
    for run, summary in report["runs"].items():
        lines.append(
            f"{run:10s}{summary['frames']:7d}{summary['vehicles']:9d}{summary['predictions']:7d}"
            f"{summary['true_positives']:5d}{summary['false_positives']:5d}{summary['false_negatives']:5d}"
            f"{fmt(summary['precision'], 2):>11s}{fmt(summary['recall'], 2):>9s}{fmt(summary['f1'], 2):>7s}"
            f"{fmt(summary['mean_matched_iou'], 2):>10s}{fmt(summary['runtime_mean_ms'], 2):>10s}"
        )
    lines.append("")
    lines.append("recall by range (mixed run):")
    for label, values in report["runs"].get("mixed", {}).get("recall_by_range", {}).items():
        lines.append(
            f"  {label:10s} {values['matched']:4d}/{values['vehicles']:<4d} {fmt(values['recall'], 2)}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic ground-truth benchmark for the vehicle-edge detector.")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="frames per run (>= 1)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="base random seed")
    parser.add_argument(
        "--runs",
        default=",".join(RUNS),
        help=f"comma-separated runs to execute (default: {','.join(RUNS)})",
    )
    parser.add_argument("--examples", type=int, default=0, help="save this many annotated example frames")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "docs" / "results"), help="example output directory")
    parser.add_argument("--report-path", default=None, help="optional path for a JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frames < 1:
        print("error: --frames must be at least 1", file=sys.stderr)
        return 1
    runs = tuple(part.strip() for part in args.runs.split(",") if part.strip())
    unknown = [run for run in runs if run not in RUNS]
    if unknown:
        print(f"error: unknown run(s): {', '.join(unknown)}", file=sys.stderr)
        return 1

    report = run_benchmark(
        frames=args.frames,
        seed=args.seed,
        runs=runs,
        example_count=args.examples,
        out_dir=Path(args.out_dir),
    )
    report["command"] = "python scripts/benchmark_vehicles.py " + " ".join(
        sys.argv[1:] if argv is None else argv
    )
    report["opencv_version"] = cv2.__version__
    report["numpy_version"] = np.__version__
    report["score_threshold"] = SCORE_THRESHOLD
    report["height_width_ratio"] = HEIGHT_WIDTH_RATIO
    report["camera"] = {
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "focal_px": FOCAL_PX,
        "camera_height_m": CAMERA_HEIGHT_M,
        "vehicle_width_m": VEHICLE_WIDTH_M,
        "vehicle_height_m": VEHICLE_HEIGHT_M,
    }

    print(format_report(report))
    if args.report_path:
        Path(args.report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        print(f"\nreport written to {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

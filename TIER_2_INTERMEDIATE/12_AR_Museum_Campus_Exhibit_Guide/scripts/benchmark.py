#!/usr/bin/env python3
"""Synthetic benchmark for marker detection and pose accuracy.

Each case renders one marker card into a frame from a camera with known
intrinsics, at a known distance, yaw angle and small random roll and pitch.
The frame is then passed to the real ArUco detector and the real solvePnP
estimator, and the result is compared against the pose that produced it:

* detection rate - the marker was found at all;
* corner error - mean distance in pixels between detected and true corners;
* reprojection error - mean distance in pixels between the detected corners
  and the corners reprojected from the estimated pose;
* rotation error - geodesic angle in degrees between estimated and true
  rotation;
* translation error - distance in metres between estimated and true position.

The scene is rendered, not photographed: ground truth is exact by
construction. See the README for what that does and does not establish.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --seed 20261220 --output-dir docs/results
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ar_exhibit.calibration import CameraIntrinsics  # noqa: E402
from ar_exhibit.markers import MarkerDetector, marker_object_points  # noqa: E402
from ar_exhibit.pose import (  # noqa: E402
    PoseEstimationError,
    estimate_marker_pose,
    rotation_error_degrees,
    translation_error_m,
)
from ar_exhibit.synthetic import (  # noqa: E402
    MarkerPlacement,
    SyntheticCamera,
    pose_facing_camera,
    project_points,
    render_scene,
)

SEED = 20261220
MARKER_LENGTH_M = 0.15
DISTANCES_M = (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
ANGLES_DEG = (0, 15, 30, 45, 60, 70)
MARKER_IDS = (0, 1, 2)
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FOCAL_PX = 900.0
NOISE_SIGMA = 3.0
BLUR_SIGMA = 1.0
ROLL_RANGE_DEG = 8.0
PITCH_RANGE_DEG = 6.0


@dataclass(frozen=True)
class BenchmarkCase:
    """One rendered scene with a single marker at a known pose."""

    index: int
    marker_id: int
    distance_m: float
    yaw_deg: float
    roll_deg: float
    pitch_deg: float
    centre: tuple[float, float]
    rvec: np.ndarray
    tvec: np.ndarray


@dataclass
class BenchmarkSummary:
    rows: list[dict] = field(default_factory=list)
    cells: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def build_cases(
    distances: Sequence[float] = DISTANCES_M,
    angles: Sequence[float] = ANGLES_DEG,
    marker_ids: Sequence[int] = MARKER_IDS,
    seed: int = SEED,
) -> list[BenchmarkCase]:
    """Enumerate the cases in a fixed order from a fixed seed."""
    generator = np.random.default_rng(seed)
    cases: list[BenchmarkCase] = []
    for distance in distances:
        for angle in angles:
            for marker_id in marker_ids:
                roll = float(generator.uniform(-ROLL_RANGE_DEG, ROLL_RANGE_DEG))
                pitch = float(generator.uniform(-PITCH_RANGE_DEG, PITCH_RANGE_DEG))
                centre = (
                    float(generator.uniform(-0.10, 0.10) * distance),
                    float(generator.uniform(-0.06, 0.06) * distance),
                )
                rvec, tvec = pose_facing_camera(
                    distance, yaw_deg=angle, pitch_deg=pitch, roll_deg=roll, center=centre
                )
                cases.append(
                    BenchmarkCase(
                        index=len(cases),
                        marker_id=marker_id,
                        distance_m=float(distance),
                        yaw_deg=float(angle),
                        roll_deg=roll,
                        pitch_deg=pitch,
                        centre=centre,
                        rvec=rvec,
                        tvec=tvec,
                    )
                )
    return cases


def run_case(
    case: BenchmarkCase,
    camera: SyntheticCamera,
    detector: MarkerDetector,
    intrinsics: CameraIntrinsics,
    marker_length: float = MARKER_LENGTH_M,
    seed: int = SEED,
) -> dict:
    """Render one case, run detection and pose estimation, and score it."""
    frame = render_scene(
        [MarkerPlacement(case.marker_id, case.rvec, case.tvec)],
        camera,
        marker_length=marker_length,
        seed=seed + case.index,
        noise_sigma=NOISE_SIGMA,
        blur_sigma=BLUR_SIGMA,
    )

    true_corners = project_points(
        marker_object_points(marker_length),
        case.rvec,
        case.tvec,
        camera.camera_matrix,
        camera.dist_coeffs,
    )
    true_side_px = float(
        np.linalg.norm(np.roll(true_corners, -1, axis=0) - true_corners, axis=1).mean()
    )

    row = {
        "index": case.index,
        "marker_id": case.marker_id,
        "distance_m": case.distance_m,
        "yaw_deg": case.yaw_deg,
        "roll_deg": round(case.roll_deg, 4),
        "pitch_deg": round(case.pitch_deg, 4),
        "true_side_px": round(true_side_px, 3),
        "detected": False,
        "pose_estimated": False,
    }

    detections = detector.detect(frame)
    match = next((item for item in detections if item.marker_id == case.marker_id), None)
    if match is None:
        row["detected_marker_ids"] = [item.marker_id for item in detections]
        return row

    row["detected"] = True
    row["corner_error_px"] = round(
        float(np.linalg.norm(np.asarray(match.corners, float) - true_corners, axis=1).mean()), 4
    )

    try:
        pose = estimate_marker_pose(match.corners, intrinsics, marker_length, case.marker_id)
    except PoseEstimationError as error:
        row["pose_error"] = str(error)
        return row

    row.update(
        {
            "pose_estimated": True,
            "reprojection_error_px": round(pose.reprojection_error_px, 4),
            "rotation_error_deg": round(
                rotation_error_degrees(pose.rotation_matrix, _rotation_of(case)), 4
            ),
            "translation_error_m": round(translation_error_m(pose.translation, case.tvec), 5),
            "distance_estimate_m": round(pose.distance_m, 4),
            "ambiguous": bool(pose.ambiguous),
        }
    )
    return row


def _rotation_of(case: BenchmarkCase) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(case.rvec, dtype=np.float64).reshape(3, 1))[0]


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def aggregate(rows: Sequence[dict]) -> list[dict]:
    """Group rows into (distance, yaw) cells with the reported metrics."""
    cells = []
    for distance in sorted({row["distance_m"] for row in rows}):
        for angle in sorted({row["yaw_deg"] for row in rows if row["distance_m"] == distance}):
            group = [row for row in rows if row["distance_m"] == distance and row["yaw_deg"] == angle]
            estimated = [row for row in group if row["pose_estimated"]]
            cells.append(
                {
                    "distance_m": distance,
                    "yaw_deg": angle,
                    "cases": len(group),
                    "detected": sum(1 for row in group if row["detected"]),
                    "detection_rate": sum(1 for row in group if row["detected"]) / len(group),
                    "median_side_px": _median([row["true_side_px"] for row in group]),
                    "median_corner_error_px": _median(
                        [row["corner_error_px"] for row in estimated]
                    ),
                    "median_reprojection_error_px": _median(
                        [row["reprojection_error_px"] for row in estimated]
                    ),
                    "median_rotation_error_deg": _median(
                        [row["rotation_error_deg"] for row in estimated]
                    ),
                    "median_translation_error_m": _median(
                        [row["translation_error_m"] for row in estimated]
                    ),
                    "ambiguous": sum(1 for row in estimated if row["ambiguous"]),
                }
            )
    return cells


def distance_summary(cells: Sequence[dict]) -> list[dict]:
    """Pool all viewing angles at each distance into one row."""
    summary = []
    for distance in sorted({cell["distance_m"] for cell in cells}):
        group = [cell for cell in cells if cell["distance_m"] == distance]
        cases = sum(cell["cases"] for cell in group)
        detected = sum(cell["detected"] for cell in group)
        summary.append(
            {
                "distance_m": distance,
                "cases": cases,
                "detection_rate": detected / cases,
                "median_side_px": _median([cell["median_side_px"] for cell in group]),
                "median_rotation_error_deg": _median(
                    [cell["median_rotation_error_deg"] for cell in group]
                ),
                "median_reprojection_error_px": _median(
                    [cell["median_reprojection_error_px"] for cell in group]
                ),
                "median_translation_error_m": _median(
                    [cell["median_translation_error_m"] for cell in group]
                ),
                "ambiguous_cells": sum(1 for cell in group if cell["ambiguous"]),
            }
        )
    return summary


def angle_summary(cells: Sequence[dict], reference_distance: float) -> list[dict]:
    """Pool the three markers at each angle for one reference distance."""
    summary = []
    for angle in sorted({cell["yaw_deg"] for cell in cells}):
        cell = next(
            (
                item
                for item in cells
                if item["yaw_deg"] == angle and item["distance_m"] == reference_distance
            ),
            None,
        )
        if cell is None:
            continue
        summary.append(
            {
                "yaw_deg": angle,
                "detection_rate": cell["detection_rate"],
                "median_side_px": cell["median_side_px"],
                "median_rotation_error_deg": cell["median_rotation_error_deg"],
                "median_reprojection_error_px": cell["median_reprojection_error_px"],
            }
        )
    return summary


def degradation_summary(cells: Sequence[dict]) -> dict:
    """Read the thresholds where detection or pose accuracy breaks down."""
    summary: dict = {"by_angle": {}, "by_distance": {}}

    for angle in sorted({cell["yaw_deg"] for cell in cells}):
        group = sorted(
            (cell for cell in cells if cell["yaw_deg"] == angle), key=lambda cell: cell["distance_m"]
        )
        full = [cell["distance_m"] for cell in group if cell["detection_rate"] >= 1.0]
        degraded = [cell for cell in group if cell["detection_rate"] < 1.0]
        summary["by_angle"][str(int(angle))] = {
            "largest_distance_full_detection_m": max(full) if full else None,
            "first_distance_below_full_detection_m": degraded[0]["distance_m"] if degraded else None,
            "detection_rate_at_largest_distance": group[-1]["detection_rate"],
            "median_rotation_error_at_largest_distance_deg": group[-1][
                "median_rotation_error_deg"
            ],
        }

    for distance in sorted({cell["distance_m"] for cell in cells}):
        group = sorted(
            (cell for cell in cells if cell["distance_m"] == distance), key=lambda cell: cell["yaw_deg"]
        )
        full = [cell["yaw_deg"] for cell in group if cell["detection_rate"] >= 1.0]
        over_two = [cell["yaw_deg"] for cell in group if (cell["median_rotation_error_deg"] or 0) > 2.0]
        over_five = [cell["yaw_deg"] for cell in group if (cell["median_rotation_error_deg"] or 0) > 5.0]
        summary["by_distance"][f"{distance:g}"] = {
            "largest_angle_full_detection_deg": max(full) if full else None,
            "first_angle_over_2deg_rotation_error": min(over_two) if over_two else None,
            "first_angle_over_5deg_rotation_error": min(over_five) if over_five else None,
        }

    return summary


def _format_grid(cells: Sequence[dict], value_key: str, fmt: str, scale: float = 1.0) -> list[str]:
    distances = sorted({cell["distance_m"] for cell in cells})
    angles = sorted({cell["yaw_deg"] for cell in cells})
    lookup = {(cell["distance_m"], cell["yaw_deg"]): cell for cell in cells}

    header = "| distance | " + " | ".join(f"{int(angle)} deg" for angle in angles) + " |"
    divider = "|---" * (len(angles) + 1) + "|"
    lines = [header, divider]
    for distance in distances:
        values = []
        for angle in angles:
            cell = lookup[(distance, angle)]
            value = cell[value_key]
            values.append("n/a" if value is None or (isinstance(value, float) and np.isnan(value)) else format(value * scale, fmt))
        lines.append(f"| {distance:g} m | " + " | ".join(values) + " |")
    return lines


def markdown_tables(cells: Sequence[dict], reference_distance: float = 1.0) -> str:
    distances = distance_summary(cells)
    lines = [
        "Pooled over all viewing angles:",
        "",
        "| distance | marker size | detection rate | rotation error | reprojection error |",
        "|---|---|---|---|---|",
    ]
    for row in distances:
        lines.append(
            "| {:.1f} m | {:.0f} px | {:.2f} | {:.2f} deg | {:.2f} px |".format(
                row["distance_m"],
                row["median_side_px"],
                row["detection_rate"],
                row["median_rotation_error_deg"],
                row["median_reprojection_error_px"],
            )
        )

    lines += [
        "",
        f"By viewing angle at {reference_distance:g} m:",
        "",
        "| viewing angle | marker size | detection rate | rotation error | reprojection error |",
        "|---|---|---|---|---|",
    ]
    for row in angle_summary(cells, reference_distance):
        lines.append(
            "| {:.0f} deg | {:.0f} px | {:.2f} | {:.2f} deg | {:.2f} px |".format(
                row["yaw_deg"],
                row["median_side_px"],
                row["detection_rate"],
                row["median_rotation_error_deg"],
                row["median_reprojection_error_px"],
            )
        )

    sections = [
        *lines,
        "",
        "Detection rate by distance and viewing angle (fraction of 3 markers detected):",
        "",
        *_format_grid(cells, "detection_rate", ".2f"),
        "",
        "Median rotation error in degrees (detected markers only):",
        "",
        *_format_grid(cells, "median_rotation_error_deg", ".2f"),
        "",
        "Median reprojection error in pixels (detected markers only):",
        "",
        *_format_grid(cells, "median_reprojection_error_px", ".2f"),
        "",
        "Median marker size in pixels:",
        "",
        *_format_grid(cells, "median_side_px", ".0f"),
        "",
    ]
    return "\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--marker-length", type=float, default=MARKER_LENGTH_M)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "docs" / "results")
    parser.add_argument("--quiet", action="store_true", help="only write the output files")
    args = parser.parse_args(argv)

    camera = SyntheticCamera.default(CAMERA_WIDTH, CAMERA_HEIGHT, FOCAL_PX)
    intrinsics = camera.intrinsics()
    detector = MarkerDetector()
    cases = build_cases(seed=args.seed)

    rows = []
    for case in cases:
        rows.append(
            run_case(case, camera, detector, intrinsics, args.marker_length, seed=args.seed)
        )

    cells = aggregate(rows)
    detection_rate = sum(1 for row in rows if row["detected"]) / len(rows)
    pose_rows = [row for row in rows if row["pose_estimated"]]

    metadata = {
        "seed": args.seed,
        "command": "python scripts/benchmark.py --seed {} --marker-length {}".format(
            args.seed, args.marker_length
        ),
        "marker_length_m": args.marker_length,
        "dictionary": detector.dictionary_name,
        "camera": {
            "width": camera.width,
            "height": camera.height,
            "focal_px": FOCAL_PX,
            "distortion": "none (ideal pinhole)",
        },
        "distances_m": list(DISTANCES_M),
        "angles_deg": list(ANGLES_DEG),
        "marker_ids": list(MARKER_IDS),
        "roll_range_deg": [-ROLL_RANGE_DEG, ROLL_RANGE_DEG],
        "pitch_range_deg": [-PITCH_RANGE_DEG, PITCH_RANGE_DEG],
        "noise_sigma": NOISE_SIGMA,
        "blur_sigma": BLUR_SIGMA,
        "cases": len(rows),
        "detection_rate": detection_rate,
        "pose_estimates": len(pose_rows),
        "median_rotation_error_deg": _median([row["rotation_error_deg"] for row in pose_rows]),
        "median_reprojection_error_px": _median(
            [row["reprojection_error_px"] for row in pose_rows]
        ),
        "median_translation_error_m": _median([row["translation_error_m"] for row in pose_rows]),
        "ambiguous_poses": sum(1 for row in pose_rows if row["ambiguous"]),
        "rotation_error_over_10deg": sum(
            1 for row in pose_rows if row["rotation_error_deg"] > 10.0
        ),
        "max_rotation_error_deg": max(row["rotation_error_deg"] for row in pose_rows),
        "max_reprojection_error_px": max(row["reprojection_error_px"] for row in pose_rows),
        "distance_summary": distance_summary(cells),
        "angle_summary_at_1m": angle_summary(cells, 1.0),
        "degradation": degradation_summary(cells),
        "evaluation": "synthetic renders with exact ground-truth poses",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "benchmark_results.json"
    results_path.write_text(
        json.dumps({"metadata": metadata, "cells": cells, "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    tables_path = args.output_dir / "benchmark_tables.md"
    tables_path.write_text(markdown_tables(cells) + "\n", encoding="utf-8")

    if not args.quiet:
        print(f"cases: {len(rows)}")
        print(f"detection rate: {detection_rate:.4f} ({sum(1 for row in rows if row['detected'])}/{len(rows)})")
        print(f"pose estimates: {len(pose_rows)}")
        print(f"median rotation error: {metadata['median_rotation_error_deg']:.3f} deg")
        print(f"median reprojection error: {metadata['median_reprojection_error_px']:.3f} px")
        print(f"median translation error: {metadata['median_translation_error_m']:.4f} m")
        print(f"ambiguous poses: {metadata['ambiguous_poses']}")
        print()
        print(markdown_tables(cells))
        print()
        print("degradation summary:")
        print(json.dumps(metadata["degradation"], indent=2))
        print()
        print(f"wrote {results_path}")
        print(f"wrote {tables_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

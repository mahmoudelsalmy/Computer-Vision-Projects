"""Reproducible benchmark of the produce sizer on synthetic ground truth.

Every case is a rendered plane with a printed ArUco marker of known side length
and one to four produce items of known true dimensions, seen under a randomised
camera pose and photometric conditions. The pipeline measures each item; the
measurements are matched to ground truth and the errors are aggregated.

Two measurement modes are compared on the same geometry:

``homography``
    The default pipeline: the reference marker gives a plane homography, the
    image is rectified to a metric top-down view, and lengths are read off the
    rectified plane. Correct for any camera tilt about the plane normal.

``scalar``
    The original approach: one scale factor in millimetres per pixel, taken from
    the marker, applied to lengths measured in the raw image. Correct only when
    the camera is perpendicular to the plane.

Both modes run on the same rendered scenes. The scalar mode has no plane frame,
so its detections are matched to ground truth through the scene geometry that
produced the render; matching only assigns identities and does not touch the
measured lengths.

Run:
    python scripts/benchmark.py --cases 120 --seed 20261220
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from src import calibration as calibration_module  # noqa: E402
from src import pipeline, segmentation  # noqa: E402
from src import measurement as measurement_module  # noqa: E402
from synthetic_scene import render_scene  # noqa: E402

DEFAULT_TILTS = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)
MATCH_RADIUS_MM = 25.0


def _match(
    ground_truth: Sequence,
    measurements: Sequence,
    origin_mm: Tuple[float, float],
    radius_mm: float = MATCH_RADIUS_MM,
) -> Tuple[List[Tuple[object, object]], List[object], List[object]]:
    """Greedy nearest-centroid matching between ground truth and measurements."""
    remaining = list(range(len(measurements)))
    pairs: List[Tuple[object, object]] = []
    unmatched_gt: List[object] = []
    for item in ground_truth:
        centre = np.array(item.centre_mm) - np.array(origin_mm)
        best_index = None
        best_distance = radius_mm
        for index in remaining:
            measured = measurements[index]
            distance = float(
                np.hypot(measured.centroid_mm[0] - centre[0], measured.centroid_mm[1] - centre[1])
            )
            if distance < best_distance:
                best_distance = distance
                best_index = index
        if best_index is None:
            unmatched_gt.append(item)
        else:
            pairs.append((item, measurements[best_index]))
            remaining.remove(best_index)
    return pairs, unmatched_gt, [measurements[i] for i in remaining]


def measure_with_homography(scene) -> Dict[str, object]:
    """Run the full pipeline on a scene and return a case record."""
    record: Dict[str, object] = {
        "case": scene.case_index,
        "tilt_true": round(scene.tilt_deg, 2),
        "marker_found": False,
        "tilt_est": None,
        "corner_error_px": None,
        "mm_per_px": None,
    }
    try:
        calibration = calibration_module.calibrate_from_image(scene.image)
    except calibration_module.CalibrationError:
        record["items"] = [
            {
                "gt_major_mm": round(item.major_mm, 2),
                "gt_minor_mm": round(item.minor_mm, 2),
                "colour": item.colour,
                "occluded": item.occluded,
                "matched": False,
            }
            for item in scene.items
        ]
        record["false_positives"] = 0
        return record
    record["marker_found"] = True
    record["tilt_est"] = round(float(calibration.tilt_deg), 2)
    record["mm_per_px"] = round(float(calibration.mm_per_px), 5)
    record["corner_error_px"] = round(
        float(np.linalg.norm(calibration.corners_px - scene.marker_corners_px, axis=1).mean()), 3
    )
    result = pipeline.analyze(scene.image, calibration)
    pairs, unmatched_gt, false_positives = _match(
        scene.items, result.measurements, scene.marker_origin_mm
    )
    rows = []
    for item, measured in pairs:
        rows.append(
            {
                "gt_major_mm": round(item.major_mm, 2),
                "gt_minor_mm": round(item.minor_mm, 2),
                "meas_major_mm": round(measured.width_mm, 2),
                "meas_minor_mm": round(measured.height_mm, 2),
                "err_major_mm": round(measured.width_mm - item.major_mm, 2),
                "err_minor_mm": round(measured.height_mm - item.minor_mm, 2),
                "colour": item.colour,
                "occluded": item.occluded,
                "matched": True,
            }
        )
    for item in unmatched_gt:
        rows.append(
            {
                "gt_major_mm": round(item.major_mm, 2),
                "gt_minor_mm": round(item.minor_mm, 2),
                "colour": item.colour,
                "occluded": item.occluded,
                "matched": False,
            }
        )
    record["items"] = rows
    record["false_positives"] = len(false_positives)
    record["rectified_px_per_mm"] = round(float(result.px_per_mm), 3)
    return record


def measure_with_scalar(scene, calibration) -> Dict[str, object]:
    """Measure the same scene with a single millimetres-per-pixel scale."""
    px_per_mm = 1.0 / calibration.mm_per_px
    result = segmentation.segment(
        scene.image,
        px_per_mm=px_per_mm,
        min_area_mm2=pipeline.AnalysisParams().min_area_mm2,
        exclude_mask=segmentation.marker_exclusion_mask(
            calibration, scene.image.shape, margin_px=6
        ),
    )
    measurements = measurement_module.measure_items(result.contours, px_per_mm=px_per_mm)
    # The scalar model has no plane frame: anchor it on the detected marker corner
    # and locate each ground-truth item through the render geometry, so that
    # matching does not depend on the measurement being correct.
    expected: List[np.ndarray] = []
    for item in scene.items:
        projected = cv2.perspectiveTransform(
            np.array([[[item.centre_mm[0], item.centre_mm[1]]]], dtype=np.float64),
            scene.homography_world_to_image,
        ).reshape(-1, 2)[0]
        expected.append(projected * calibration.mm_per_px)
    remaining = list(range(len(measurements)))
    rows = []
    for item, centre in zip(scene.items, expected):
        best_index = None
        best_distance = MATCH_RADIUS_MM
        for index in remaining:
            measured = measurements[index]
            distance = float(
                np.hypot(measured.centroid_mm[0] - centre[0], measured.centroid_mm[1] - centre[1])
            )
            if distance < best_distance:
                best_distance = distance
                best_index = index
        if best_index is None:
            rows.append(
                {
                    "gt_major_mm": round(item.major_mm, 2),
                    "gt_minor_mm": round(item.minor_mm, 2),
                    "occluded": item.occluded,
                    "matched": False,
                }
            )
            continue
        measured = measurements[best_index]
        remaining.remove(best_index)
        rows.append(
            {
                "gt_major_mm": round(item.major_mm, 2),
                "gt_minor_mm": round(item.minor_mm, 2),
                "err_major_mm": round(measured.width_mm - item.major_mm, 2),
                "err_minor_mm": round(measured.height_mm - item.minor_mm, 2),
                "occluded": item.occluded,
                "matched": True,
            }
        )
    return {"items": rows, "false_positives": len(remaining)}


def _error_stats(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    matched = [row for row in rows if row.get("matched")]
    if not matched:
        return {"n_items": 0}
    err_major = np.array([row["err_major_mm"] for row in matched], dtype=float)
    err_minor = np.array([row["err_minor_mm"] for row in matched], dtype=float)
    gt_major = np.array([row["gt_major_mm"] for row in matched], dtype=float)
    gt_minor = np.array([row["gt_minor_mm"] for row in matched], dtype=float)
    absolute = np.concatenate([np.abs(err_major), np.abs(err_minor)])
    percentage = np.concatenate(
        [np.abs(err_major) / gt_major * 100.0, np.abs(err_minor) / gt_minor * 100.0]
    )
    return {
        "n_items": int(len(matched)),
        "mae_mm": float(absolute.mean()),
        "median_abs_error_mm": float(np.median(absolute)),
        "p95_abs_error_mm": float(np.percentile(absolute, 95)),
        "max_abs_error_mm": float(absolute.max()),
        "mape_percent": float(percentage.mean()),
        "bias_mm": float(np.concatenate([err_major, err_minor]).mean()),
        "mae_width_mm": float(np.abs(err_major).mean()),
        "mae_height_mm": float(np.abs(err_minor).mean()),
    }


def summarise(records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total_gt = 0
    matched = 0
    false_positives = 0
    all_rows: List[Dict[str, object]] = []
    for record in records:
        total_gt += len(record["items"])
        false_positives += int(record["false_positives"])
        for row in record["items"]:
            all_rows.append({**row, "tilt_true": record["tilt_true"]})
            if row.get("matched"):
                matched += 1
    detected = [record for record in records if record.get("marker_found")]
    corner_errors = [
        record["corner_error_px"] for record in detected
        if record.get("corner_error_px") is not None
    ]
    tilt_errors = [
        abs(record["tilt_est"] - record["tilt_true"])
        for record in detected
        if record.get("tilt_est") is not None
    ]
    tilts = sorted({row["tilt_true"] for row in all_rows})
    by_tilt = []
    for tilt in tilts:
        rows = [row for row in all_rows if row["tilt_true"] == tilt]
        stats = _error_stats(rows)
        stats["tilt_deg"] = tilt
        by_tilt.append(stats)
    clean = [row for row in all_rows if not row.get("occluded")]
    occluded = [row for row in all_rows if row.get("occluded")]
    by_tilt_clean = []
    for tilt in tilts:
        rows = [row for row in clean if row["tilt_true"] == tilt]
        stats = _error_stats(rows)
        stats["tilt_deg"] = tilt
        by_tilt_clean.append(stats)
    return {
        "cases": len(records),
        "reference_detection_rate": len(detected) / max(len(records), 1),
        "mean_corner_error_px": float(np.mean(corner_errors)) if corner_errors else None,
        "max_corner_error_px": float(np.max(corner_errors)) if corner_errors else None,
        "mean_tilt_estimate_error_deg": float(np.mean(tilt_errors)) if tilt_errors else None,
        "ground_truth_items": total_gt,
        "matched_items": matched,
        "item_recall": matched / max(total_gt, 1),
        "false_positives": false_positives,
        "overall": _error_stats(all_rows),
        "unoccluded": _error_stats(clean),
        "occluded": _error_stats(occluded),
        "by_tilt": by_tilt,
        "by_tilt_unoccluded": by_tilt_clean,
    }


def _plot(summary: Dict[str, object], scalar_summary: Optional[Dict[str, object]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=130)
    tilts = [row["tilt_deg"] for row in summary["by_tilt"] if row.get("n_items")]
    mae = [row["mae_mm"] for row in summary["by_tilt"] if row.get("n_items")]
    axes[0].plot(tilts, mae, marker="o", color="#1f5fa8", label="homography, all items")
    clean_tilts = [row["tilt_deg"] for row in summary["by_tilt_unoccluded"] if row.get("n_items")]
    clean_mae = [row["mae_mm"] for row in summary["by_tilt_unoccluded"] if row.get("n_items")]
    axes[0].plot(clean_tilts, clean_mae, marker="^", color="#2f8f5b",
                 label="homography, unoccluded")
    if scalar_summary is not None:
        scalar_tilts = [row["tilt_deg"] for row in scalar_summary["by_tilt"] if row.get("n_items")]
        scalar_mae = [row["mae_mm"] for row in scalar_summary["by_tilt"] if row.get("n_items")]
        axes[0].plot(scalar_tilts, scalar_mae, marker="s", color="#b8442a", label="scalar scale")
    axes[0].set_xlabel("true camera tilt (degrees)")
    axes[0].set_ylabel("mean absolute error (mm)")
    axes[0].set_title("Absolute size error vs camera tilt")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(tilts, [row["mape_percent"] for row in summary["by_tilt"] if row.get("n_items")],
                 marker="o", color="#1f5fa8", label="homography, all items")
    axes[1].plot(clean_tilts, [row["mape_percent"] for row in summary["by_tilt_unoccluded"]
                               if row.get("n_items")],
                 marker="^", color="#2f8f5b", label="homography, unoccluded")
    if scalar_summary is not None:
        axes[1].plot(
            [row["tilt_deg"] for row in scalar_summary["by_tilt"] if row.get("n_items")],
            [row["mape_percent"] for row in scalar_summary["by_tilt"] if row.get("n_items")],
            marker="s", color="#b8442a", label="scalar scale, all items")
    axes[1].set_xlabel("true camera tilt (degrees)")
    axes[1].set_ylabel("mean absolute percentage error (%)")
    axes[1].set_title("Relative error vs camera tilt")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=120, help="number of synthetic cases")
    parser.add_argument("--seed", type=int, default=20261220, help="random seed")
    parser.add_argument("--out", default="docs/results", help="output directory")
    parser.add_argument("--tilts", default=",".join(str(t) for t in DEFAULT_TILTS),
                        help="comma-separated true tilt angles in degrees")
    parser.add_argument("--no-scalar", action="store_true",
                        help="skip the scalar-scale comparison pass")
    parser.add_argument("--save-samples", action="store_true",
                        help="write sample input, annotated and rectified images")
    args = parser.parse_args(argv)

    tilts = [float(value) for value in args.tilts.split(",") if value.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    records: List[Dict[str, object]] = []
    samples_saved = 0
    for case_index in range(args.cases):
        tilt = tilts[case_index % len(tilts)]
        scene = render_scene(case_index, args.seed, tilt)
        records.append(measure_with_homography(scene))
        if args.save_samples and case_index in (0, 3, 5):
            calibration = calibration_module.calibrate_from_image(scene.image)
            result = pipeline.analyze(scene.image, calibration)
            annotated = pipeline.annotate(scene.image, result)
            tag = f"case_{case_index:03d}_tilt{int(round(tilt))}"
            half = cv2.resize(
                scene.image, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA
            )
            annotated_small = cv2.resize(
                annotated, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA
            )
            cv2.imwrite(str(out_dir / f"{tag}_input.png"), half)
            cv2.imwrite(str(out_dir / f"{tag}_annotated.png"), annotated_small)
            rectified = result.rectified
            scale = min(1.0, 800.0 / max(rectified.shape[:2]))
            cv2.imwrite(
                str(out_dir / f"{tag}_rectified.png"),
                cv2.resize(rectified, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            )
            samples_saved += 1
        if (case_index + 1) % 20 == 0:
            print(f"  {case_index + 1}/{args.cases} cases", flush=True)

    summary = summarise(records)
    summary["seed"] = args.seed
    summary["command"] = "python scripts/benchmark.py " + " ".join(sys.argv[1:])
    summary["tilts"] = tilts
    summary["elapsed_seconds"] = round(time.time() - started, 1)

    scalar_summary = None
    if not args.no_scalar:
        print("running scalar-scale comparison", flush=True)
        scalar_records: List[Dict[str, object]] = []
        for case_index in range(args.cases):
            tilt = tilts[case_index % len(tilts)]
            scene = render_scene(case_index, args.seed, tilt)
            try:
                calibration = calibration_module.calibrate_from_image(scene.image)
            except calibration_module.CalibrationError:
                continue
            record = measure_with_scalar(scene, calibration)
            scalar_records.append(
                {
                    "tilt_true": round(scene.tilt_deg, 2),
                    "items": record["items"],
                    "false_positives": record["false_positives"],
                    "marker_found": True,
                }
            )
        scalar_summary = summarise(scalar_records)
        scalar_summary["note"] = "same scenes as the homography pass"

    with open(out_dir / "benchmark_summary.json", "w", encoding="utf-8") as handle:
        json.dump(
            {"homography": summary, "scalar": scalar_summary}, handle, indent=2
        )
        handle.write("\n")

    with open(out_dir / "benchmark_cases.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["case", "tilt_true_deg", "tilt_est_deg", "marker_found", "corner_error_px",
             "colour", "occluded", "matched", "gt_major_mm", "gt_minor_mm",
             "meas_major_mm", "meas_minor_mm", "err_major_mm", "err_minor_mm"]
        )
        for record in records:
            for row in record["items"]:
                writer.writerow(
                    [record["case"], record["tilt_true"], record["tilt_est"],
                     record["marker_found"], record["corner_error_px"], row.get("colour"),
                     row.get("occluded"), row.get("matched"), row.get("gt_major_mm"),
                     row.get("gt_minor_mm"), row.get("meas_major_mm"),
                     row.get("meas_minor_mm"), row.get("err_major_mm"), row.get("err_minor_mm")]
                )

    _plot(summary, scalar_summary, out_dir / "error_vs_tilt.png")

    print()
    print(f"cases                 {summary['cases']}")
    print(f"reference detected    {summary['reference_detection_rate'] * 100:.1f}%")
    if summary["mean_corner_error_px"] is not None:
        print(f"mean corner error     {summary['mean_corner_error_px']:.2f} px")
    if summary["mean_tilt_estimate_error_deg"] is not None:
        print(f"mean tilt error       {summary['mean_tilt_estimate_error_deg']:.2f} deg")
    print(f"item recall           {summary['item_recall'] * 100:.1f}% "
          f"({summary['matched_items']}/{summary['ground_truth_items']})")
    print(f"false positives       {summary['false_positives']}")
    print()
    print(f"{'tilt':>5} {'n':>4} {'MAE mm':>8} {'MAPE %':>8} {'bias mm':>9}")
    for row in summary["by_tilt"]:
        if not row.get("n_items"):
            continue
        print(f"{row['tilt_deg']:>5.0f} {row['n_items']:>4} {row['mae_mm']:>8.2f} "
              f"{row['mape_percent']:>8.2f} {row['bias_mm']:>9.2f}")
    print()
    print()
    print(f"{'tilt':>5} {'n_clean':>7} {'MAE mm':>8} {'MAPE %':>8}")
    for row in summary["by_tilt_unoccluded"]:
        if not row.get("n_items"):
            continue
        print(f"{row['tilt_deg']:>5.0f} {row['n_items']:>7} {row['mae_mm']:>8.2f} {row['mape_percent']:>8.2f}")
    print()
    for label in ("overall", "unoccluded", "occluded"):
        stats = summary[label]
        if stats.get("n_items"):
            print(f"{label:>11}: n={stats['n_items']:>4} MAE={stats['mae_mm']:.2f} mm "
                  f"MAPE={stats['mape_percent']:.2f}% bias={stats['bias_mm']:+.2f} mm")
    if scalar_summary is not None:
        print()
        print(f"{'tilt':>5} {'MAE mm (homography)':>20} {'MAE mm (scalar)':>16}")
        for row, scalar_row in zip(summary["by_tilt"], scalar_summary["by_tilt"]):
            if not row.get("n_items"):
                continue
            print(f"{row['tilt_deg']:>5.0f} {row['mae_mm']:>20.2f} "
                  f"{scalar_row.get('mae_mm', float('nan')):>16.2f}")
    print()
    print(f"elapsed {summary['elapsed_seconds']} s, outputs in {out_dir}")
    if args.save_samples:
        print(f"saved {samples_saved} sample cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())

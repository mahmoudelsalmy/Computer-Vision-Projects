"""Reproducible synthetic benchmark for the panorama stitcher.

The benchmark renders scenes with known geometry, crops overlapping views with
known ground-truth homographies, runs the real stitching pipeline on them, and
measures how well the result matches the ground truth.

Usage (from the project directory):

    python scripts/benchmark.py --seed 2026 --scenes 24
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.metrics import psnr, ssim  # noqa: E402
from scripts.synthetic_scene import (  # noqa: E402
    make_scene_case,
    panorama_coverage,
    panorama_reference,
    reference_homographies,
)
from src.errors import StitchingError  # noqa: E402
from src.homography import transform_points  # noqa: E402
from src.stitch import stitch_images  # noqa: E402

DEFAULT_SEED = 2026
DEFAULT_SCENES = 24
REPROJECTION_GRID = 25
# A stitch whose views land more than this far from their true position is
# visibly wrong, even though the pipeline returned a panorama.
CORRECTNESS_THRESHOLD_PX = 5.0


def _reprojection_error(result, case, ground_truth) -> tuple[float, float]:
    """Mean and max distance (px) between estimated and ground-truth placement."""
    view_w, view_h = case.view_size
    axis_x = np.linspace(0.0, view_w - 1.0, REPROJECTION_GRID)
    axis_y = np.linspace(0.0, view_h - 1.0, REPROJECTION_GRID)
    grid = np.stack(np.meshgrid(axis_x, axis_y), axis=-1).reshape(-1, 2)

    errors = []
    for index in range(1, len(case.views)):
        estimated = transform_points(result.homographies[index], grid)
        expected = transform_points(ground_truth[index], grid)
        errors.append(np.linalg.norm(estimated - expected, axis=1))
    if not errors:
        return 0.0, 0.0
    stacked = np.concatenate(errors)
    return float(stacked.mean()), float(stacked.max())


def evaluate_scene(case, blend_method: str, stitch_options: dict) -> dict:
    """Run the stitcher on one scene and compare it with the ground truth."""
    record = {
        "n_views": len(case.views),
        "overlap": round(case.overlap, 4),
        "angles_deg": [round(angle, 3) for angle in case.angles_deg],
        "view_size": list(case.view_size),
        "success": False,
    }

    started = time.perf_counter()
    try:
        result = stitch_images(case.images, blend_method=blend_method, crop=False, **stitch_options)
    except StitchingError as error:
        record["seconds"] = round(time.perf_counter() - started, 3)
        record["error"] = str(error)
        return record
    record["seconds"] = round(time.perf_counter() - started, 3)

    ground_truth = reference_homographies(case)
    reference = panorama_reference(case, result.canvas)
    truth_coverage = panorama_coverage(case, result.canvas)

    estimated_coverage = result.coverage > 0
    content = truth_coverage > 0
    overlap = truth_coverage >= 2

    kernel = np.ones((5, 5), dtype=np.uint8)
    eroded_overlap = cv2.erode(overlap.astype(np.uint8), kernel).astype(bool)
    measured = eroded_overlap & estimated_coverage
    if measured.sum() < 100:
        measured = overlap & estimated_coverage
    if measured.sum() < 100:
        record["error"] = "too few pixels in the ground-truth overlap region to score"
        return record

    reprojection_mean, reprojection_max = _reprojection_error(result, case, ground_truth)

    record.update(
        {
            "success": True,
            "panorama_size": [int(result.panorama.shape[1]), int(result.panorama.shape[0])],
            "pairs": [
                {
                    "left": report.left,
                    "right": report.right,
                    "matches": report.matches,
                    "inliers": report.inliers,
                    "inlier_ratio": round(report.inlier_ratio, 4),
                    "overlap_ncc": round(report.overlap_ncc, 4),
                    "projected_left_center_x": round(report.projected_left_center_x, 2),
                    "projected_center_x": round(report.projected_center_x, 2),
                    "projected_right_center_x": round(report.projected_right_center_x, 2),
                }
                for report in result.pairs
            ],
            "reprojection_mean_px": round(reprojection_mean, 3),
            "reprojection_max_px": round(reprojection_max, 3),
            "correct": bool(reprojection_mean <= CORRECTNESS_THRESHOLD_PX),
            "psnr_overlap_db": round(psnr(reference, result.panorama, measured), 3),
            "ssim_overlap": round(ssim(reference, result.panorama, measured), 4),
            "psnr_full_db": round(psnr(reference, result.panorama, content & estimated_coverage), 3),
            "ssim_full": round(ssim(reference, result.panorama, content & estimated_coverage), 4),
            "coverage_completeness": round(float((estimated_coverage & content).sum() / content.sum()), 4),
            "overlap_pixels": int(measured.sum()),
        }
    )
    return record


def summarise(records: list) -> dict:
    """Aggregate per-scene records into one summary block."""
    successes = [record for record in records if record["success"]]
    failures = [record for record in records if not record["success"]]

    def _mean(values):
        return float(np.mean(values)) if values else float("nan")

    def _std(values):
        return float(np.std(values)) if values else float("nan")

    psnr_values = [record["psnr_overlap_db"] for record in successes]
    ssim_values = [record["ssim_overlap"] for record in successes]
    reprojection_values = [record["reprojection_mean_px"] for record in successes]
    correct = [record for record in successes if record.get("correct", False)]
    return {
        "scenes": len(records),
        "successful": len(successes),
        "failed": len(failures),
        "success_rate": round(len(successes) / len(records), 4) if records else 0.0,
        "reprojection_mean_px": round(_mean(reprojection_values), 3),
        "reprojection_median_px": round(float(np.median(reprojection_values)), 3) if reprojection_values else float("nan"),
        "correct": len(correct),
        "incorrect": len(successes) - len(correct),
        "reprojection_max_px": round(
            max((record["reprojection_max_px"] for record in successes), default=float("nan")), 3
        ),
        "psnr_overlap_db_mean": round(_mean(psnr_values), 3),
        "psnr_overlap_db_std": round(_std(psnr_values), 3),
        "ssim_overlap_mean": round(_mean(ssim_values), 4),
        "ssim_overlap_std": round(_std(ssim_values), 4),
        "coverage_completeness_mean": round(_mean([record["coverage_completeness"] for record in successes]), 4),
        "seconds_mean": round(_mean([record["seconds"] for record in records]), 3),
        "failures": [{"scene": record["scene"], "error": record.get("error", "")} for record in failures],
    }


def run_benchmark(arguments) -> dict:
    """Generate the scenes once and evaluate every requested blend method on them."""
    rng = np.random.default_rng(arguments.seed)
    scene_settings = []
    for _ in range(arguments.scenes):
        n_views = int(rng.integers(arguments.min_views, arguments.max_views + 1))
        overlap = float(rng.uniform(arguments.overlap_min, arguments.overlap_max))
        scene_settings.append((n_views, overlap))

    cases = []
    for index, (n_views, overlap) in enumerate(scene_settings):
        cases.append(
            make_scene_case(
                seed=arguments.seed + index,
                view_size=(arguments.view_width, arguments.view_height),
                n_views=n_views,
                overlap=overlap,
                max_rotation_deg=arguments.max_rotation,
            )
        )

    stitch_options = {
        "ratio": arguments.ratio,
        "n_features": arguments.features,
        "ransac_threshold": arguments.ransac_threshold,
    }

    results = {}
    for blend_method in arguments.blends:
        records = []
        for index, case in enumerate(cases):
            record = {"scene": index}
            record.update(evaluate_scene(case, blend_method, stitch_options))
            records.append(record)
            if not arguments.quiet:
                if record["success"]:
                    detail = (
                        f"psnr {record['psnr_overlap_db']:.2f} dB, "
                        f"ssim {record['ssim_overlap']:.3f}, "
                        f"reproj {record['reprojection_mean_px']:.2f} px"
                    )
                else:
                    detail = record.get("error", "")
                status = "ok" if record["success"] else "FAILED"
                print(f"[{blend_method}] scene {index + 1}/{len(cases)}: {status} - {detail}", flush=True)
        results[blend_method] = {"summary": summarise(records), "scenes": records}

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:]),
        "seed": arguments.seed,
        "scene_count": arguments.scenes,
        "config": {
            "view_width": arguments.view_width,
            "view_height": arguments.view_height,
            "min_views": arguments.min_views,
            "max_views": arguments.max_views,
            "overlap_min": arguments.overlap_min,
            "overlap_max": arguments.overlap_max,
            "max_rotation_deg": arguments.max_rotation,
            "ratio": arguments.ratio,
            "features": arguments.features,
            "ransac_threshold": arguments.ransac_threshold,
        },
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "results": results,
    }


def print_summary(payload: dict) -> None:
    print()
    print("| Blend | Scenes | Stitched | Within 5 px | Mean reproj. (px) | Max reproj. (px) | PSNR overlap (dB) | SSIM overlap | Coverage |")
    print("|---|---|---|---|---|---|---|---|---|")
    for blend_method, block in payload["results"].items():
        summary = block["summary"]
        print(
            f"| {blend_method} | {summary['scenes']} | {summary['successful']}/{summary['scenes']} "
            f"| {summary['correct']}/{summary['scenes']} "
            f"| {summary['reprojection_mean_px']:.2f} | {summary['reprojection_max_px']:.2f} "
            f"| {summary['psnr_overlap_db_mean']:.2f} +/- {summary['psnr_overlap_db_std']:.2f} "
            f"| {summary['ssim_overlap_mean']:.3f} +/- {summary['ssim_overlap_std']:.3f} "
            f"| {summary['coverage_completeness_mean'] * 100:.1f}% |"
        )
    for blend_method, block in payload["results"].items():
        for failure in block["summary"]["failures"]:
            print(f"failure [{blend_method}] scene {failure['scene']}: {failure['error']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic ground-truth benchmark for the panorama stitcher.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"random seed (default: {DEFAULT_SEED})")
    parser.add_argument("--scenes", type=int, default=DEFAULT_SCENES, help=f"number of scenes (default: {DEFAULT_SCENES})")
    parser.add_argument("--view-width", type=int, default=720, help="width of each synthetic view (default: 720)")
    parser.add_argument("--view-height", type=int, default=540, help="height of each synthetic view (default: 540)")
    parser.add_argument("--min-views", type=int, default=2, help="minimum views per scene (default: 2)")
    parser.add_argument("--max-views", type=int, default=4, help="maximum views per scene (default: 4)")
    parser.add_argument("--overlap-min", type=float, default=0.30, help="minimum overlap fraction (default: 0.30)")
    parser.add_argument("--overlap-max", type=float, default=0.55, help="maximum overlap fraction (default: 0.55)")
    parser.add_argument("--max-rotation", type=float, default=5.0, help="maximum view rotation in degrees (default: 5.0)")
    parser.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio-test threshold (default: 0.75)")
    parser.add_argument("--features", type=int, default=4000, help="ORB features per view (default: 4000)")
    parser.add_argument("--ransac-threshold", type=float, default=4.0, help="RANSAC threshold in pixels (default: 4.0)")
    parser.add_argument(
        "--blends",
        nargs="+",
        default=["feather", "multiband"],
        choices=["feather", "multiband"],
        help="blend methods to evaluate (default: feather multiband)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "results" / "benchmark.json",
        help="where to write the JSON report",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-scene progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    payload = run_benchmark(arguments)
    print_summary(payload)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

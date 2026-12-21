"""Synthetic ground-truth benchmark for the lane-marking detector.

Scenes are rendered from an analytic road model rather than filmed, so the true
lane boundaries are known exactly instead of being annotated by hand.

Camera model (pinhole, no lens distortion, no pitch):

    u = cx + f * X / Z
    v = cy + f * H / Z

``X`` is the lateral distance from the camera axis in metres, ``Z`` the distance
ahead, ``H`` the camera height, ``f`` the focal length in pixels. A lane
boundary at lateral offset ``X0`` and heading ``psi`` relative to the camera
axis satisfies ``X(Z) = X0 + Z * tan(psi)``, so substituting ``f / Z =
(v - cy) / H`` gives

    u(v) = cx + f * tan(psi) + (X0 / H) * (v - cy)

The projection of a straight boundary is therefore a straight image line whose
slope is ``X0 / H`` and whose value at the horizon row is ``cx + f tan(psi)``.
Both ground-truth parameters can be recovered from a fitted line, which is what
this benchmark compares against.

Usage:
    python scripts/benchmark.py --frames 100 --seed 20261220

The command that produced the numbers in the project README is recorded in the
report written by ``--report-path``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from main import detect_lanes  # noqa: E402  (path set up above)

# ---------------------------------------------------------------------------
# Camera and road geometry
# ---------------------------------------------------------------------------

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 360
FOCAL_PX = 350.0
CAMERA_HEIGHT_M = 1.4
PRINCIPAL_X = IMAGE_WIDTH / 2.0
HORIZON_Y = IMAGE_HEIGHT / 2.0

LANE_HALF_WIDTH_M = 1.75
MARKING_WIDTH_M = 0.15
Z_NEAR_M = 2.5
Z_FAR_M = 25.0

# Scene randomisation ranges. These are fixed before any measurement is taken.
LATERAL_OFFSET_RANGE_M = (-0.25, 0.25)
HEADING_RANGE_DEG = (-2.0, 2.0)
LIGHT_SCALE_RANGE = (0.65, 1.25)
LIGHT_OFFSET_RANGE = (-20.0, 20.0)
NOISE_SIGMA_RANGE = (1.5, 8.0)
DASH_PATTERN_M = (3.0, 6.0)  # dash length, gap length

DEFAULT_SEED = 20261220
DEFAULT_FRAMES = 100

# A fit counts as valid when both boundaries are within these tolerances.
# 0.25 m is roughly half a lane-marking width of lateral error at the camera
# plane and 2 degrees is about a tenth of a typical lane change angle.
LATERAL_TOLERANCE_M = 0.25
HEADING_TOLERANCE_DEG = 2.0

EXAMPLE_CATEGORIES = ("solid", "dashed", "occluded", "failure")


# ---------------------------------------------------------------------------
# Projection helpers
# ---------------------------------------------------------------------------


def project(x_m: float, z_m: float) -> tuple[float, float]:
    """Project a point on the road plane to pixel coordinates."""
    u = PRINCIPAL_X + FOCAL_PX * x_m / z_m
    v = HORIZON_Y + FOCAL_PX * CAMERA_HEIGHT_M / z_m
    return u, v


def ground_truth_line(x0_m: float, heading_rad: float) -> tuple[float, float]:
    """Return ``(slope, u_at_horizon)`` of a lane boundary."""
    slope = x0_m / CAMERA_HEIGHT_M
    intercept = PRINCIPAL_X + FOCAL_PX * math.tan(heading_rad)
    return slope, intercept


def line_to_parameters(line, horizon_y: float = HORIZON_Y) -> tuple[float, float]:
    """Recover ``(slope, u_at_horizon)`` from a fitted ``(x1, y1, x2, y2)`` line."""
    x_bottom, y_bottom, x_top, y_top = (float(v) for v in line)
    slope = (x_bottom - x_top) / (y_bottom - y_top)
    u_horizon = x_bottom + slope * (horizon_y - y_bottom)
    return slope, u_horizon


def slope_to_lateral_offset(slope: float) -> float:
    """Lateral offset in metres at the camera plane for an image-line slope."""
    return slope * CAMERA_HEIGHT_M


def intercept_to_heading_deg(u_horizon: float) -> float:
    """Heading angle in degrees for the image-line value at the horizon row."""
    return math.degrees(math.atan((u_horizon - PRINCIPAL_X) / FOCAL_PX))


# ---------------------------------------------------------------------------
# Scene rendering
# ---------------------------------------------------------------------------


@dataclass
class Scene:
    """One randomised road scene and its ground truth."""

    lateral_offset_m: float
    heading_deg: float
    light_scale: float
    light_offset: float
    noise_sigma: float
    dashed: bool
    occluded_side: str | None

    @property
    def left_offset_m(self) -> float:
        return self.lateral_offset_m - LANE_HALF_WIDTH_M

    @property
    def right_offset_m(self) -> float:
        return self.lateral_offset_m + LANE_HALF_WIDTH_M


def sample_scene(rng: np.random.Generator, dash_rate: float, occlusion_rate: float) -> Scene:
    """Draw one random scene configuration."""
    occluded_side = None
    if occlusion_rate > 0 and rng.random() < occlusion_rate:
        occluded_side = "left" if rng.random() < 0.5 else "right"
    return Scene(
        lateral_offset_m=float(rng.uniform(*LATERAL_OFFSET_RANGE_M)),
        heading_deg=float(rng.uniform(*HEADING_RANGE_DEG)),
        light_scale=float(rng.uniform(*LIGHT_SCALE_RANGE)),
        light_offset=float(rng.uniform(*LIGHT_OFFSET_RANGE)),
        noise_sigma=float(rng.uniform(*NOISE_SIGMA_RANGE)),
        dashed=bool(dash_rate > 0 and rng.random() < dash_rate),
        occluded_side=occluded_side,
    )


def _marking_quad(
    x0_m: float,
    heading_rad: float,
    z_near: float,
    z_far: float,
    half_width_m: float = MARKING_WIDTH_M / 2.0,
) -> np.ndarray:
    tan_h = math.tan(heading_rad)
    near_left = project(x0_m - half_width_m + z_near * tan_h, z_near)
    near_right = project(x0_m + half_width_m + z_near * tan_h, z_near)
    far_right = project(x0_m + half_width_m + z_far * tan_h, z_far)
    far_left = project(x0_m - half_width_m + z_far * tan_h, z_far)
    return np.array([near_left, near_right, far_right, far_left], dtype=np.float32)


def render_road(rng: np.random.Generator, scene: Scene) -> np.ndarray:
    """Render the background: sky above the horizon, textured asphalt below."""
    frame = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    horizon_row = int(round(HORIZON_Y))

    sky = int(rng.integers(150, 215))
    frame[:horizon_row] = (sky, sky - 5 if sky > 5 else sky, sky - 15 if sky > 15 else sky)

    asphalt = int(rng.integers(55, 90))
    road = np.full((IMAGE_HEIGHT - horizon_row, IMAGE_WIDTH, 3), asphalt, dtype=np.uint8)
    texture = rng.normal(0.0, 7.0, road.shape[:2])
    road = np.clip(road.astype(np.float32) + texture[:, :, None], 0, 255).astype(np.uint8)

    # Longitudinal streaks of slightly different tarmac, a common real-road cue.
    for _ in range(int(rng.integers(3, 9))):
        start_x = int(rng.integers(0, IMAGE_WIDTH))
        end_x = int(rng.integers(0, IMAGE_WIDTH))
        shade = int(rng.integers(-18, 19))
        cv2.line(
            road,
            (start_x, road.shape[0] - 1),
            (end_x, 0),
            tuple(int(np.clip(asphalt + shade, 0, 255)) for _ in range(3)),
            int(rng.integers(2, 6)),
        )

    frame[horizon_row:] = road
    return frame


def render_markings(frame: np.ndarray, scene: Scene) -> np.ndarray:
    """Draw the two lane boundaries, solid or dashed."""
    paint = int(np.clip(205 + (scene.light_scale - 1.0) * 60, 150, 255))
    color = (paint, paint, paint)
    heading_rad = math.radians(scene.heading_deg)

    for x0_m in (scene.left_offset_m, scene.right_offset_m):
        if scene.dashed:
            dash, gap = DASH_PATTERN_M
            z = Z_NEAR_M
            while z < Z_FAR_M:
                z_end = min(z + dash, Z_FAR_M)
                quad = _marking_quad(x0_m, heading_rad, z, z_end)
                cv2.fillPoly(frame, [np.round(quad).astype(np.int32)], color)
                z = z_end + gap
        else:
            quad = _marking_quad(x0_m, heading_rad, Z_NEAR_M, Z_FAR_M)
            cv2.fillPoly(frame, [np.round(quad).astype(np.int32)], color)
    return frame


def render_occlusion(frame: np.ndarray, rng: np.random.Generator, scene: Scene) -> np.ndarray:
    """Cover part of one boundary with an opaque patch (vehicle, debris, shadow)."""
    if scene.occluded_side is None:
        return frame

    x0_m = scene.left_offset_m if scene.occluded_side == "left" else scene.right_offset_m
    heading_rad = math.radians(scene.heading_deg)
    z_center = float(rng.uniform(5.0, 12.0))
    length_m = float(rng.uniform(1.5, 4.0))
    z_near = max(Z_NEAR_M, z_center - length_m / 2.0)
    z_far = z_center + length_m / 2.0
    quad = _marking_quad(x0_m, heading_rad, z_near, z_far, half_width_m=float(rng.uniform(0.5, 1.1)))
    shade = int(rng.integers(25, 65))
    cv2.fillPoly(frame, [np.round(quad).astype(np.int32)], (shade, shade, shade))
    return frame


def render_scene(rng: np.random.Generator, scene: Scene) -> np.ndarray:
    """Render one full frame for ``scene``."""
    frame = render_road(rng, scene)
    frame = render_markings(frame, scene)
    frame = render_occlusion(frame, rng, scene)

    frame = frame.astype(np.float32) * scene.light_scale + scene.light_offset
    frame += rng.normal(0.0, scene.noise_sigma, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_side(line, x0_m: float, heading_deg: float) -> dict:
    """Compare a fitted line with the ground-truth boundary."""
    gt_slope, gt_intercept = ground_truth_line(x0_m, math.radians(heading_deg))
    slope, u_horizon = line_to_parameters(line)
    offset_error = slope_to_lateral_offset(slope) - slope_to_lateral_offset(gt_slope)
    heading_error = intercept_to_heading_deg(u_horizon) - intercept_to_heading_deg(gt_intercept)
    return {"lateral_offset_error_m": offset_error, "heading_error_deg": heading_error}


def is_within_tolerance(row: dict) -> bool:
    """True when both boundaries were fitted and both are within tolerance."""
    if not (row["left_detected"] and row["right_detected"]):
        return False
    return all(
        abs(row[side]["lateral_offset_error_m"]) <= LATERAL_TOLERANCE_M
        and abs(row[side]["heading_error_deg"]) <= HEADING_TOLERANCE_DEG
        for side in ("left", "right")
    )


def run_benchmark(
    frames: int,
    seed: int,
    occlusion_rate: float,
    dash_rate: float,
    example_count: int,
    out_dir: Path,
) -> dict:
    """Render ``frames`` scenes, run the detector and collect measurements."""
    rng = np.random.default_rng(seed)
    results: list[dict] = []
    runtimes_ms: list[float] = []
    saved_examples: list[int] = []
    saved_categories: set[str] = set()
    jpeg_options = [cv2.IMWRITE_JPEG_QUALITY, 90]

    if example_count > 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    for index in range(frames):
        scene = sample_scene(rng, dash_rate, occlusion_rate)
        frame = render_scene(rng, scene)

        start = time.perf_counter()
        detection = detect_lanes(frame)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        runtimes_ms.append(elapsed_ms)

        row = {
            "frame": index,
            "lateral_offset_m": scene.lateral_offset_m,
            "heading_deg": scene.heading_deg,
            "dashed": scene.dashed,
            "occluded_side": scene.occluded_side,
            "left_detected": detection.left_line is not None,
            "right_detected": detection.right_line is not None,
            "runtime_ms": elapsed_ms,
        }
        if detection.left_line is not None:
            row["left"] = evaluate_side(detection.left_line, scene.left_offset_m, scene.heading_deg)
        if detection.right_line is not None:
            row["right"] = evaluate_side(detection.right_line, scene.right_offset_m, scene.heading_deg)
        row["within_tolerance"] = is_within_tolerance(row)
        results.append(row)

        if detection.detected and len(saved_examples) < example_count:
            if not row["within_tolerance"]:
                category = "failure"
            elif scene.occluded_side is not None:
                category = "occluded"
            elif scene.dashed:
                category = "dashed"
            else:
                category = "solid"
            # Prefer one example per category, then take any detected frame.
            if category not in saved_categories or len(saved_categories) == len(EXAMPLE_CATEGORIES):
                prefix = "failure_" if category == "failure" else ""
                cv2.imwrite(
                    str(out_dir / f"{prefix}frame_{index:03d}_overlay.jpg"),
                    detection.overlay,
                    jpeg_options,
                )
                cv2.imwrite(
                    str(out_dir / f"{prefix}frame_{index:03d}_input.jpg"),
                    frame,
                    jpeg_options,
                )
                saved_examples.append(index)
                saved_categories.add(category)

    return summarise(results, runtimes_ms, frames, seed, occlusion_rate, dash_rate, saved_examples)


def summarise(
    results: list[dict],
    runtimes_ms: list[float],
    frames: int,
    seed: int,
    occlusion_rate: float,
    dash_rate: float,
    saved_examples: list[int] | None = None,
) -> dict:
    """Aggregate per-frame rows into the reported metrics."""
    both = sum(1 for r in results if r["left_detected"] and r["right_detected"])
    left_hits = sum(1 for r in results if r["left_detected"])
    right_hits = sum(1 for r in results if r["right_detected"])

    lat_errors: list[float] = []
    heading_errors: list[float] = []
    per_side: dict[str, dict] = {}
    for side in ("left", "right"):
        side_lat = [r[side]["lateral_offset_error_m"] for r in results if side in r]
        side_head = [r[side]["heading_error_deg"] for r in results if side in r]
        lat_errors.extend(side_lat)
        heading_errors.extend(side_head)
        per_side[side] = {
            "detections": len(side_lat),
            "lateral_mae_m": float(np.mean(np.abs(side_lat))) if side_lat else None,
            "lateral_median_abs_m": float(np.median(np.abs(side_lat))) if side_lat else None,
            "lateral_bias_m": float(np.mean(side_lat)) if side_lat else None,
            "heading_mae_deg": float(np.mean(np.abs(side_head))) if side_head else None,
            "heading_median_abs_deg": float(np.median(np.abs(side_head))) if side_head else None,
            "heading_bias_deg": float(np.mean(side_head)) if side_head else None,
        }

    lat_abs = np.abs(lat_errors) if lat_errors else np.array([])
    head_abs = np.abs(heading_errors) if heading_errors else np.array([])

    # Failure breakdown: how often was a boundary missed when it was not occluded?
    misses_unoccluded = sum(
        1
        for r in results
        for side in ("left", "right")
        if not r[f"{side}_detected"] and r["occluded_side"] != side
    )
    misses_occluded = sum(
        1
        for r in results
        for side in ("left", "right")
        if not r[f"{side}_detected"] and r["occluded_side"] == side
    )

    valid_frames = sum(1 for r in results if r["within_tolerance"])

    return {
        "frames": frames,
        "seed": seed,
        "occlusion_rate": occlusion_rate,
        "dash_rate": dash_rate,
        "success_rate_both_sides": both / frames,
        "left_detection_rate": left_hits / frames,
        "right_detection_rate": right_hits / frames,
        "valid_fit_rate": valid_frames / frames,
        "valid_fit_frames": valid_frames,
        "lateral_tolerance_m": LATERAL_TOLERANCE_M,
        "heading_tolerance_deg": HEADING_TOLERANCE_DEG,
        "misses_unoccluded": misses_unoccluded,
        "misses_occluded": misses_occluded,
        "detected_sides": len(lat_errors),
        "lateral_mae_m": float(np.mean(lat_abs)) if lat_abs.size else None,
        "lateral_median_abs_m": float(np.median(lat_abs)) if lat_abs.size else None,
        "lateral_p95_abs_m": float(np.percentile(lat_abs, 95)) if lat_abs.size else None,
        "lateral_max_abs_m": float(np.max(lat_abs)) if lat_abs.size else None,
        "lateral_bias_m": float(np.mean(lat_errors)) if lat_errors else None,
        "heading_mae_deg": float(np.mean(head_abs)) if head_abs.size else None,
        "heading_median_abs_deg": float(np.median(head_abs)) if head_abs.size else None,
        "heading_p95_abs_deg": float(np.percentile(head_abs, 95)) if head_abs.size else None,
        "heading_max_abs_deg": float(np.max(head_abs)) if head_abs.size else None,
        "heading_bias_deg": float(np.mean(heading_errors)) if heading_errors else None,
        "runtime_mean_ms": float(np.mean(runtimes_ms)),
        "runtime_p95_ms": float(np.percentile(runtimes_ms, 95)),
        "saved_examples": saved_examples or [],
        "per_side": per_side,
    }


def format_report(summary: dict) -> str:
    """Render the summary as a plain-text table for the terminal."""
    def fmt(value, digits=3):
        return "n/a" if value is None else f"{value:.{digits}f}"

    lines = [
        f"frames: {summary['frames']}   seed: {summary['seed']}"
        f"   occlusion_rate: {summary['occlusion_rate']}   dash_rate: {summary['dash_rate']}",
        "",
        f"{'metric':42s}{'value':>12s}",
        f"{'-' * 54}",
        f"{'both boundaries fitted':42s}{summary['success_rate_both_sides'] * 100:11.1f}%",
        f"{'left boundary fitted':42s}{summary['left_detection_rate'] * 100:11.1f}%",
        f"{'right boundary fitted':42s}{summary['right_detection_rate'] * 100:11.1f}%",
        f"{'both fitted within tolerance':42s}{summary['valid_fit_rate'] * 100:11.1f}%",
        f"{'  lateral tolerance (m)':42s}{summary['lateral_tolerance_m']:12.2f}",
        f"{'  heading tolerance (deg)':42s}{summary['heading_tolerance_deg']:12.2f}",
        f"{'lateral offset MAE (m)':42s}{fmt(summary['lateral_mae_m']):>12s}",
        f"{'lateral offset median abs (m)':42s}{fmt(summary['lateral_median_abs_m']):>12s}",
        f"{'lateral offset p95 abs (m)':42s}{fmt(summary['lateral_p95_abs_m']):>12s}",
        f"{'lateral offset max abs (m)':42s}{fmt(summary['lateral_max_abs_m']):>12s}",
        f"{'lateral offset bias (m)':42s}{fmt(summary['lateral_bias_m']):>12s}",
        f"{'heading MAE (deg)':42s}{fmt(summary['heading_mae_deg']):>12s}",
        f"{'heading median abs (deg)':42s}{fmt(summary['heading_median_abs_deg']):>12s}",
        f"{'heading p95 abs (deg)':42s}{fmt(summary['heading_p95_abs_deg']):>12s}",
        f"{'heading max abs (deg)':42s}{fmt(summary['heading_max_abs_deg']):>12s}",
        f"{'heading bias (deg)':42s}{fmt(summary['heading_bias_deg']):>12s}",
        f"{'runtime mean (ms/frame)':42s}{summary['runtime_mean_ms']:12.2f}",
        f"{'runtime p95 (ms/frame)':42s}{summary['runtime_p95_ms']:12.2f}",
        "",
        "per side:",
    ]
    for side, values in summary["per_side"].items():
        lines.append(
            f"  {side:5s} detections {values['detections']:3d}"
            f"   lateral MAE {fmt(values['lateral_mae_m'])} m"
            f"   median {fmt(values['lateral_median_abs_m'])} m"
            f"   heading MAE {fmt(values['heading_mae_deg'])} deg"
            f"   median {fmt(values['heading_median_abs_deg'])} deg"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic ground-truth benchmark for the lane detector.")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="number of frames to render (>= 1)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed for scene generation")
    parser.add_argument(
        "--occlusion-rate",
        type=float,
        default=0.25,
        help="fraction of frames with part of one boundary occluded",
    )
    parser.add_argument(
        "--dash-rate",
        type=float,
        default=0.5,
        help="fraction of frames with dashed instead of solid markings",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=0,
        help="save this many input/overlay PNG pairs for detected frames",
    )
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "docs" / "results"), help="example output directory")
    parser.add_argument("--report-path", default=None, help="optional path for a JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frames < 1:
        print("error: --frames must be at least 1", file=sys.stderr)
        return 1

    summary = run_benchmark(
        frames=args.frames,
        seed=args.seed,
        occlusion_rate=args.occlusion_rate,
        dash_rate=args.dash_rate,
        example_count=args.examples,
        out_dir=Path(args.out_dir),
    )
    summary["command"] = "python scripts/benchmark.py " + " ".join(sys.argv[1:] if argv is None else argv)
    summary["opencv_version"] = cv2.__version__
    summary["numpy_version"] = np.__version__
    summary["camera"] = {
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "focal_px": FOCAL_PX,
        "camera_height_m": CAMERA_HEIGHT_M,
        "lane_half_width_m": LANE_HALF_WIDTH_M,
        "lateral_offset_range_m": LATERAL_OFFSET_RANGE_M,
        "heading_range_deg": HEADING_RANGE_DEG,
    }

    print(format_report(summary))
    if args.report_path:
        Path(args.report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        print(f"\nreport written to {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

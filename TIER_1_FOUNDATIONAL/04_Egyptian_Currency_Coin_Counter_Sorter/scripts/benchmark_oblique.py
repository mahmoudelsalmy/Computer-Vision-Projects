"""Controlled oblique-coin geometry benchmark for circle vs ellipse sizing.

This is a diagnostic benchmark, not a claim of real-photo accuracy. It renders
isolated coins with known diameters, applies an orthographic tilt (vertical
foreshortening), and compares Hough-circle sizing with contour ellipse sizing.
The major ellipse axis preserves the physical diameter under this model.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from coin_counter.detection import detect_circles  # noqa: E402


def render_coin(diameter_px: int, angle_deg: float, rng: np.random.Generator):
    radius = diameter_px // 2
    size = diameter_px + 100
    image = np.full((size, size), 190, dtype=np.uint8)
    centre = (size // 2, size // 2)
    cv2.circle(image, centre, radius, 75, -1, cv2.LINE_AA)
    cv2.circle(image, centre, radius, 35, 2, cv2.LINE_AA)
    # Mild surface detail and sensor noise prevent a perfectly binary toy edge.
    for _ in range(6):
        x = int(rng.integers(centre[0] - radius // 2, centre[0] + radius // 2))
        y = int(rng.integers(centre[1] - radius // 2, centre[1] + radius // 2))
        cv2.line(image, (x - 5, y), (x + 5, y), 95, 1, cv2.LINE_AA)
    image = cv2.GaussianBlur(image, (3, 3), 0.7)
    image = np.clip(image.astype(np.float32) + rng.normal(0, 1.5, image.shape), 0, 255).astype(np.uint8)

    # Orthographic tilt: the projected circle is an ellipse with minor axis
    # D*cos(theta) and major axis D. Keep the centre fixed.
    scale_y = max(0.15, float(np.cos(np.deg2rad(angle_deg))))
    transform = np.array([[1.0, 0.0, 0.0], [0.0, scale_y, centre[1] * (1.0 - scale_y)]], dtype=np.float32)
    warped = cv2.warpAffine(image, transform, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=190)
    return warped, radius, scale_y


def measure_ellipse(image: np.ndarray):
    # The controlled scene has a dark coin against a bright background. Threshold
    # and contour fitting provide a reproducible ellipse-only geometry baseline.
    _, binary = cv2.threshold(image, 130, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 5]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    (cx, cy), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
    return float(max(axis_a, axis_b)), float(min(axis_a, axis_b))


def measure_hough(image: np.ndarray):
    circles = cv2.HoughCircles(
        image, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
        param1=100, param2=24, minRadius=20, maxRadius=100,
    )
    if circles is None:
        return None
    candidates = np.round(circles[0]).astype(int)
    # The rendered coin is centred; select the candidate nearest image centre.
    centre = np.array([image.shape[1] / 2, image.shape[0] / 2])
    x, y, radius = min(candidates, key=lambda c: float(np.linalg.norm(c[:2] - centre)))
    if np.linalg.norm(np.array([x, y]) - centre) > 12:
        return None
    return float(2 * radius)


def measure_pipeline(image: np.ndarray):
    """Diameter the package pipeline reports for the centred coin, in pixels."""
    circles = detect_circles(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    if not circles:
        return None
    centre = np.array([image.shape[1] / 2.0, image.shape[0] / 2.0])
    best = min(circles, key=lambda c: float(np.linalg.norm(np.array([c.x, c.y]) - centre)))
    if np.linalg.norm(np.array([best.x, best.y]) - centre) > 12:
        return None
    return float(best.diameter_px)


def run(angles, diameters, seed):
    rng = np.random.default_rng(seed)
    records = []
    for angle in angles:
        for diameter in diameters:
            image, radius, scale_y = render_coin(diameter, angle, rng)
            ellipse = measure_ellipse(image)
            hough = measure_hough(image)
            pipeline = measure_pipeline(image)
            records.append({
                "angle_deg": float(angle),
                "ground_truth_diameter_px": float(2 * radius),
                "projected_minor_axis_px": round(float(2 * radius * scale_y), 3),
                "hough_diameter_px": None if hough is None else round(hough, 3),
                "pipeline_diameter_px": None if pipeline is None else round(pipeline, 3),
                "pipeline_abs_error_px": None if pipeline is None else round(abs(pipeline - 2 * radius), 3),
                "ellipse_major_diameter_px": None if ellipse is None else round(ellipse[0], 3),
                "ellipse_minor_diameter_px": None if ellipse is None else round(ellipse[1], 3),
                "hough_abs_error_px": None if hough is None else round(abs(hough - 2 * radius), 3),
                "ellipse_major_abs_error_px": None if ellipse is None else round(abs(ellipse[0] - 2 * radius), 3),
            })
    summary = {}
    for angle in angles:
        subset = [r for r in records if r["angle_deg"] == float(angle)]
        summary[f"{angle:g}"] = {}
        for method, key in (("hough", "hough_abs_error_px"),
                            ("ellipse_major", "ellipse_major_abs_error_px"),
                            ("pipeline", "pipeline_abs_error_px")):
            values = [r[key] for r in subset if r[key] is not None]
            summary[f"{angle:g}"][method] = {
                "measured": len(values),
                "total": len(subset),
                "mae_px": round(float(np.mean(values)), 3) if values else None,
            }
    return {
        "benchmark": "controlled_orthographic_oblique_coin_geometry",
        "seed": seed,
        "angles_deg": [float(a) for a in angles],
        "diameters_px": [int(d) for d in diameters],
        "rendered_diameters_px": sorted({2 * (int(d) // 2) for d in diameters}),
        "note": "Synthetic isolated coins; the pipeline column is the diameter the package reports (sub-pixel circle fit, major axis when the outline is clearly foreshortened); odd requested diameters are rasterized to the nearest lower even pixel diameter (see rendered_diameters_px and per-record ground_truth_diameter_px). Ellipse major axis is expected to preserve diameter under orthographic tilt. Not a real-photo accuracy claim.",
        "summary": summary,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angles", nargs="+", type=float, default=[0, 15, 30, 45, 60])
    parser.add_argument("--diameters", nargs="+", type=int, default=[90, 95, 105, 115, 125])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("docs/results/oblique_geometry.json"))
    args = parser.parse_args()
    payload = run(args.angles, args.diameters, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for angle, methods in payload["summary"].items():
        print(f"{angle:>5} deg | Hough MAE={methods['hough']['mae_px']} px "
              f"({methods['hough']['measured']}/{methods['hough']['total']}) | "
              f"ellipse-major MAE={methods['ellipse_major']['mae_px']} px "
              f"({methods['ellipse_major']['measured']}/{methods['ellipse_major']['total']})")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

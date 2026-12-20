"""Reproducible synthetic benchmark for the court detector.

Each case renders a regulation tennis court from a randomly sampled camera pose
with randomised surface colour, line wear, clutter and lighting. Because the
pose is chosen by the script, the projected court corners and the exact
top-down view are known, so every number printed here is measured against an
exact reference rather than a hand annotation.

Metrics
-------
court detection success rate
    fraction of cases whose mean corner error is at most ``--tolerance`` pixels.
mean / median corner reprojection error
    mean distance in pixels between the four detected corners and the ground
    truth corners, over the cases that were detected at all.
quad IoU
    intersection over union between the detected court area and the true one.
top-down SSIM
    structural similarity between the produced top-down view and the ground
    truth render, plus the score obtained by warping the same frame with the
    *true* homography. The second number is the ceiling for that case: it is the
    best any detector could do on that frame, so the gap between the two is the
    part of the loss caused by detection error rather than by image noise.
top-down line F1
    F1 between the white-line masks of the produced and ground truth top-down
    views, with a 2 px tolerance.

Usage::

    python scripts/benchmark.py --cases 120 --seed 20261220 --out docs/results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import court  # noqa: E402
import detect  # noqa: E402
import geometry  # noqa: E402
import metrics  # noqa: E402
import render  # noqa: E402
import synth  # noqa: E402

DIFFICULTIES = ("easy", "medium", "hard")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=int, default=120, help="number of synthetic cases")
    parser.add_argument("--seed", type=int, default=20261220, help="base random seed")
    parser.add_argument("--tolerance", type=float, default=8.0,
                        help="corner error in pixels that still counts as a success")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "results",
                        help="directory for the JSON report and example images")
    parser.add_argument("--save-examples", type=int, default=4,
                        help="how many frames to save as input/detection/top-down images")
    parser.add_argument("--pixels-per-metre", type=float, default=court.DEFAULT_PIXELS_PER_METRE)
    parser.add_argument("--quiet", action="store_true", help="only print the summary table")
    parser.add_argument("--resume", action="store_true",
                        help="keep records already written to the checkpoint file")
    return parser.parse_args(argv)


def case_seed(base_seed: int, index: int) -> int:
    """Deterministic, well-spread seed for case ``index``."""
    return int((base_seed + index * 7919) % (2**31 - 1))


def run_case(index: int, base_seed: int, tolerance: float, pixels_per_metre: float) -> dict:
    difficulty = DIFFICULTIES[index % len(DIFFICULTIES)]
    seed = case_seed(base_seed, index)
    scene = synth.render_scene(seed, difficulty=difficulty)

    started = time.perf_counter()
    detection = detect.detect_court(scene.image, pixels_per_metre=pixels_per_metre)
    elapsed = time.perf_counter() - started

    truth = geometry.order_corners(scene.gt_corners)
    record = {
        "index": index,
        "seed": seed,
        "difficulty": difficulty,
        "runtime_s": round(elapsed, 3),
        "detected": detection is not None,
        "score": None if detection is None else round(float(detection.score), 4),
        "corner_error_px": None,
        "quad_iou": None,
        "ssim": None,
        "ssim_oracle": None,
        "line_f1": None,
        "line_f1_oracle": None,
    }

    oracle = render.render_topdown(scene.image, scene.gt_homography, pixels_per_metre)
    record["ssim_oracle"] = round(metrics.ssim(oracle, scene.gt_topdown), 4)
    record["line_f1_oracle"] = round(
        metrics.line_mask_f1(court.court_line_mask(pixels_per_metre, margin_px=0),
                                 _line_mask(oracle)), 4)

    if detection is not None:
        found = geometry.order_corners(detection.corners)
        errors = np.linalg.norm(found - truth, axis=1)
        record["corner_error_px"] = round(float(errors.mean()), 2)
        record["quad_iou"] = round(float(geometry.quad_iou(found, truth,
                                                           scene.image.shape[:2])), 4)
        topdown = render.render_topdown(scene.image, detection.homography, pixels_per_metre)
        record["ssim"] = round(metrics.ssim(topdown, scene.gt_topdown), 4)
        record["line_f1"] = round(
            metrics.line_mask_f1(court.court_line_mask(pixels_per_metre, margin_px=0),
                                 _line_mask(topdown)), 4)

    record["success"] = bool(record["corner_error_px"] is not None
                             and record["corner_error_px"] <= tolerance)
    return record


def _line_mask(topdown: np.ndarray) -> np.ndarray:
    """White-line mask of a top-down view, for the F1 comparison."""
    gray = cv2.cvtColor(topdown, cv2.COLOR_BGR2GRAY)
    return ((gray > 150) * 255).astype(np.uint8)


def summarise(records: list[dict], tolerance: float) -> dict:
    detected = [r for r in records if r["detected"]]
    errors = [r["corner_error_px"] for r in detected]
    summary = {
        "cases": len(records),
        "tolerance_px": tolerance,
        "detected": len(detected),
        "successes": sum(1 for r in records if r["success"]),
        "success_rate": round(sum(1 for r in records if r["success"]) / len(records), 4),
        "detection_rate": round(len(detected) / len(records), 4),
        "mean_corner_error_px": round(float(np.mean(errors)), 2) if errors else None,
        "median_corner_error_px": round(float(np.median(errors)), 2) if errors else None,
        "p95_corner_error_px": round(float(np.percentile(errors, 95)), 2) if errors else None,
        "max_corner_error_px": round(float(np.max(errors)), 2) if errors else None,
        "mean_quad_iou": round(float(np.mean([r["quad_iou"] for r in detected])), 4) if detected else None,
        "mean_ssim": round(float(np.mean([r["ssim"] for r in detected])), 4) if detected else None,
        "mean_ssim_oracle": round(float(np.mean([r["ssim_oracle"] for r in records])), 4),
        "mean_line_f1": round(float(np.mean([r["line_f1"] for r in detected])), 4) if detected else None,
        "mean_line_f1_oracle": round(float(np.mean([r["line_f1_oracle"] for r in records])), 4),
        "mean_runtime_s": round(float(np.mean([r["runtime_s"] for r in records])), 3),
        "median_runtime_s": round(float(np.median([r["runtime_s"] for r in records])), 3),
    }
    summary["per_difficulty"] = {}
    for difficulty in DIFFICULTIES:
        subset = [r for r in records if r["difficulty"] == difficulty]
        if not subset:
            continue
        detected_subset = [r for r in subset if r["detected"]]
        summary["per_difficulty"][difficulty] = {
            "cases": len(subset),
            "successes": sum(1 for r in subset if r["success"]),
            "success_rate": round(sum(1 for r in subset if r["success"]) / len(subset), 4),
            "median_corner_error_px": round(float(np.median(
                [r["corner_error_px"] for r in detected_subset])), 2) if detected_subset else None,
            "mean_ssim": round(float(np.mean([r["ssim"] for r in detected_subset])), 4)
            if detected_subset else None,
            "mean_ssim_oracle": round(float(np.mean([r["ssim_oracle"] for r in subset])), 4),
        }
    return summary


def save_examples(records: list[dict], out_dir: Path, count: int,
                  pixels_per_metre: float) -> list[str]:
    """Save a successful and a failing case as input, overlay and top-down images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen: list[dict] = []
    successes = [r for r in records if r["success"]]
    failures = [r for r in records if not r["success"]]
    if successes:
        chosen.append(max(successes, key=lambda r: r["ssim"]))
    chosen.extend(failures[:1])
    for record in records:
        if len(chosen) >= count:
            break
        if record not in chosen and record["detected"]:
            chosen.append(record)

    written = []
    for record in chosen:
        scene = synth.render_scene(record["seed"], difficulty=record["difficulty"])
        detection = detect.detect_court(scene.image, pixels_per_metre=pixels_per_metre)
        stem = f"case{record['index']:03d}_{record['difficulty']}"
        input_path = out_dir / f"{stem}_input.png"
        overlay_path = out_dir / f"{stem}_detection.png"
        topdown_path = out_dir / f"{stem}_topdown.png"
        cv2.imwrite(str(input_path), scene.image)
        cv2.imwrite(str(overlay_path), render.draw_detection(scene.image, detection))
        if detection is not None:
            topdown = render.render_topdown(scene.image, detection.homography, pixels_per_metre)
        else:
            topdown = np.zeros_like(scene.gt_topdown)
        cv2.imwrite(str(topdown_path), render.draw_court_overlay(topdown, pixels_per_metre))
        written.extend([_display_path(path) for path in
                        (input_path, overlay_path, topdown_path)])
    return written


def _load_checkpoint(path: Path) -> list[dict]:
    """Records written by an interrupted run, ignoring a half-written last line."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _display_path(path: Path) -> str:
    """Path relative to the project when possible, absolute otherwise."""
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "benchmark_cases.jsonl"

    records = _load_checkpoint(checkpoint) if args.resume else []
    done = {record["index"] for record in records}
    for index in range(args.cases):
        if index in done:
            continue
        record = run_case(index, args.seed, args.tolerance, args.pixels_per_metre)
        records.append(record)
        with checkpoint.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if not args.quiet:
            status = "ok" if record["success"] else ("miss" if record["detected"] else "none")
            error = "-" if record["corner_error_px"] is None else f"{record['corner_error_px']:7.2f}"
            ssim = "-" if record["ssim"] is None else f"{record['ssim']:.3f}"
            print(f"[{index + 1:4d}/{args.cases}] {record['difficulty']:6s} "
                  f"seed {record['seed']:<11d} {status:4s} err {error} ssim {ssim} "
                  f"{record['runtime_s']:.2f}s")

    records.sort(key=lambda record: record["index"])
    summary = summarise(records, args.tolerance)
    examples = save_examples(records, out_dir, args.save_examples, args.pixels_per_metre)

    report = {
        "generated_by": "scripts/benchmark.py",
        "command": f"python scripts/benchmark.py --cases {args.cases} --seed {args.seed} "
                   f"--tolerance {args.tolerance}",
        "seed": args.seed,
        "cases": args.cases,
        "image_size": [1280, 720],
        "pixels_per_metre": args.pixels_per_metre,
        "evaluation": "synthetic scenes with known camera poses",
        "summary": summary,
        "failures": [r for r in records if not r["success"]],
        "cases_detail": records,
        "examples": examples,
    }
    json_path = out_dir / "benchmark.json"
    json_path.write_text(json.dumps(report, indent=2))

    print()
    print(f"cases                {summary['cases']}")
    print(f"detected             {summary['detected']}")
    print(f"successes (<={args.tolerance:g} px)  {summary['successes']} "
          f"({summary['success_rate'] * 100:.1f}%)")
    print(f"corner error  mean   {summary['mean_corner_error_px']} px")
    print(f"              median {summary['median_corner_error_px']} px")
    print(f"              p95    {summary['p95_corner_error_px']} px")
    print(f"quad IoU (mean)      {summary['mean_quad_iou']}")
    print(f"top-down SSIM        {summary['mean_ssim']}  (oracle ceiling "
          f"{summary['mean_ssim_oracle']})")
    print(f"top-down line F1     {summary['mean_line_f1']}  (oracle ceiling "
          f"{summary['mean_line_f1_oracle']})")
    print(f"runtime  mean        {summary['mean_runtime_s']} s")
    print(f"report               {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

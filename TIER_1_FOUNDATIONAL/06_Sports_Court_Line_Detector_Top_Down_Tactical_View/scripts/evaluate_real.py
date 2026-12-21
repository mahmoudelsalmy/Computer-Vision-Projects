"""Evaluate the court detector on real broadcast frames with keypoint labels.

The reference is the Tennis Court Keypoints dataset (14 annotated court points
per frame, see ``docs/real-data.md``), not a rendered scene. Everything else is
deliberately the same as :mod:`scripts.benchmark`: the same detector, the same
pixels-per-metre canvas, the same corner-error, IoU, SSIM and line-F1
definitions, so the real row sits directly beside the synthetic one.

Ground truth used
-----------------
Four of the fourteen annotated points are the corners of the doubles court, in
this order in the label file::

    0  far baseline,  left doubles corner
    1  far baseline,  right doubles corner
    2  near baseline, left doubles corner
    3  near baseline, right doubles corner

The other ten points (four singles-sideline corners on the baselines, four
service-line ends, two centre-service-line ends) are *not* used for the corner
metrics: the project's court model is defined by its four boundary corners, and
those four are what the detector reports. They are used only as a check that the
labels are read correctly (see ``--dump-keypoints``).

Frame selection
---------------
Bounded and deterministic: clips are ranked by frame count, the first
``--clips`` are taken, and two frames are taken from each at the one-third and
two-thirds positions of that clip's sorted frame list. No frame is chosen by
looking at the detector's output, and the frames are never used for tuning.

Usage::

    python scripts/evaluate_real.py --dataset /path/to/tennis_court_dataset \\
        --split valid --clips 30 --out docs/results
"""
from __future__ import annotations

import argparse
import collections
import json
import os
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

#: Indices in the 14-point label that are the doubles-court corners.
BOUNDARY_INDICES = (0, 1, 2, 3)
#: The nine painted lines of the project's court model, as pairs of label indices.
#: Boundary, singles sidelines, service lines and the centre service line - the
#: same nine lines :func:`court.scoring_segments` defines, so line F1 on real
#: frames is measured against the annotation rather than against a warped frame.
LINE_INDEX_PAIRS = ((0, 1), (1, 3), (3, 2), (2, 0),
                    (4, 5), (6, 7), (8, 9), (10, 11), (12, 13))
#: Label indices that must be visible for a frame to be scored.
REQUIRED_INDICES = BOUNDARY_INDICES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="dataset root holding images/<split> and labels/<split>")
    parser.add_argument("--split", default="valid", help="split directory to read")
    parser.add_argument("--clips", type=int, default=30,
                        help="how many source clips to draw frames from")
    parser.add_argument("--frames-per-clip", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=8.0,
                        help="corner error in pixels that still counts as a success")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "results")
    parser.add_argument("--pixels-per-metre", type=float, default=court.DEFAULT_PIXELS_PER_METRE)
    parser.add_argument("--save-examples", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None,
                        help="score at most this many frames (for long runs)")
    parser.add_argument("--resume", action="store_true",
                        help="keep records already written to the checkpoint file")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def read_label(path: Path) -> np.ndarray:
    """The 14 ``(x, y, visibility)`` keypoints of a YOLO-pose label, normalised."""
    tokens = path.read_text().split()
    if len(tokens) < 5 + 14 * 3:
        raise ValueError(f"{path}: expected 5 + 42 values, got {len(tokens)}")
    values = np.asarray(tokens[5:5 + 14 * 3], dtype=np.float64).reshape(14, 3)
    return values


def select_frames(image_dir: Path, clips: int, per_clip: int) -> list[Path]:
    """Deterministic bounded subset: spread over the largest source clips."""
    by_clip: dict[str, list[Path]] = collections.defaultdict(list)
    for path in sorted(image_dir.glob("*.jpg")):
        by_clip[path.stem.rsplit("_", 1)[0]].append(path)
    chosen_clips = sorted(by_clip, key=lambda name: (-len(by_clip[name]), name))[:clips]
    picked: list[Path] = []
    for name in sorted(chosen_clips):
        frames = by_clip[name]
        for index in range(per_clip):
            position = int(len(frames) * (index + 1) / (per_clip + 1))
            picked.append(frames[min(position, len(frames) - 1)])
    return picked


def ground_truth(label: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray | None:
    """The four doubles corners in pixels, or ``None`` when the frame is unusable."""
    height, width = image_shape
    corners = []
    for index in BOUNDARY_INDICES:
        x, y, visible = label[index]
        if visible < 1:
            return None
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        corners.append((x * width, y * height))
    quad = np.asarray(corners, dtype=np.float64)
    try:
        ordered = geometry.order_corners(quad)
    except geometry.CourtGeometryError:
        return None
    if not geometry.is_convex(ordered):
        return None
    if geometry.polygon_area(ordered) < geometry.MIN_QUAD_AREA_FRACTION * width * height:
        return None
    return ordered


def annotation_line_mask(label: np.ndarray, shape: tuple[int, int],
                         thickness: int = 3) -> np.ndarray:
    """The nine model lines, drawn through the annotated keypoints, in the image."""
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    for first, second in LINE_INDEX_PAIRS:
        if label[first, 2] < 1 or label[second, 2] < 1:
            continue
        p0 = (int(round(label[first, 0] * width)), int(round(label[first, 1] * height)))
        p1 = (int(round(label[second, 0] * width)), int(round(label[second, 1] * height)))
        cv2.line(mask, p0, p1, 255, thickness, cv2.LINE_AA)
    return (mask > 127).astype(np.uint8) * 255


def projected_line_mask(homography: np.ndarray, shape: tuple[int, int],
                        pixels_per_metre: float, thickness: int = 3) -> np.ndarray:
    """The nine model lines projected into the image through a court homography."""
    height, width = shape
    inverse = np.linalg.inv(homography)
    mask = np.zeros((height, width), dtype=np.uint8)
    for start, end in court.scoring_segments():
        points = np.float32([[start[0] * pixels_per_metre, start[1] * pixels_per_metre],
                             [end[0] * pixels_per_metre, end[1] * pixels_per_metre]])
        moved = geometry.apply_homography(inverse, points)
        if not np.all(np.isfinite(moved)):
            continue
        p0, p1 = moved.astype(np.int32)
        if max(abs(p0[0]), abs(p0[1]), abs(p1[0]), abs(p1[1])) > 20000:
            continue
        cv2.line(mask, tuple(p0), tuple(p1), 255, thickness, cv2.LINE_AA)
    return (mask > 127).astype(np.uint8) * 255


def line_mask(topdown: np.ndarray) -> np.ndarray:
    """White-line mask of a top-down view, as in scripts/benchmark.py."""
    gray = cv2.cvtColor(topdown, cv2.COLOR_BGR2GRAY)
    return ((gray > 150) * 255).astype(np.uint8)


def run_case(path: Path, label_path: Path, tolerance: float,
             pixels_per_metre: float) -> dict:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot read {path}")
    truth = ground_truth(read_label(label_path), image.shape[:2])
    record = {
        "frame": path.stem,
        "clip": path.stem.rsplit("_", 1)[0],
        "skipped": truth is None,
        "runtime_s": None,
        "detected": False,
        "score": None,
        "corner_error_px": None,
        "quad_iou": None,
        "line_f1": None,
        "line_f1_oracle": None,
        "line_f1_keypoints": None,
        "line_f1_keypoints_oracle": None,
    }
    if truth is None:
        return record

    gt_homography = geometry.homography_from_quads(
        truth, court.canvas_corner_points(pixels_per_metre))

    started = time.perf_counter()
    detection = detect.detect_court(image, pixels_per_metre=pixels_per_metre)
    record["runtime_s"] = round(time.perf_counter() - started, 3)
    record["detected"] = detection is not None

    label = read_label(label_path)
    reference = annotation_line_mask(label, image.shape[:2])
    record["line_f1_keypoints_oracle"] = round(metrics.line_mask_f1(
        reference, projected_line_mask(gt_homography, image.shape[:2],
                                       pixels_per_metre)), 4)
    oracle = render.render_topdown(image, gt_homography, pixels_per_metre)
    record["line_f1_oracle"] = round(metrics.line_mask_f1(
        court.court_line_mask(pixels_per_metre, margin_px=0), line_mask(oracle)), 4)

    if detection is not None:
        found = geometry.order_corners(detection.corners)
        errors = np.linalg.norm(found - truth, axis=1)
        record["corner_error_px"] = round(float(errors.mean()), 2)
        record["score"] = round(float(detection.score), 4)
        record["quad_iou"] = round(float(geometry.quad_iou(found, truth, image.shape[:2])), 4)
        record["line_f1_keypoints"] = round(metrics.line_mask_f1(
            reference, projected_line_mask(detection.homography, image.shape[:2],
                                           pixels_per_metre)), 4)
        topdown = render.render_topdown(image, detection.homography, pixels_per_metre)
        record["line_f1"] = round(metrics.line_mask_f1(
            court.court_line_mask(pixels_per_metre, margin_px=0), line_mask(topdown)), 4)

    record["success"] = bool(record["corner_error_px"] is not None
                             and record["corner_error_px"] <= tolerance)
    return record


def summarise(records: list[dict], tolerance: float) -> dict:
    scored = [r for r in records if not r["skipped"]]
    detected = [r for r in scored if r["detected"]]
    errors = [r["corner_error_px"] for r in detected]
    summary = {
        "frames_available": len(records),
        "frames_scored": len(scored),
        "frames_skipped": len(records) - len(scored),
        "tolerance_px": tolerance,
        "detected": len(detected),
        "successes": sum(1 for r in scored if r["success"]),
        "success_rate": round(sum(1 for r in scored if r["success"]) / len(scored), 4) if scored else None,
        "detection_rate": round(len(detected) / len(scored), 4) if scored else None,
        "mean_corner_error_px": round(float(np.mean(errors)), 2) if errors else None,
        "median_corner_error_px": round(float(np.median(errors)), 2) if errors else None,
        "p95_corner_error_px": round(float(np.percentile(errors, 95)), 2) if errors else None,
        "max_corner_error_px": round(float(np.max(errors)), 2) if errors else None,
        "mean_quad_iou": round(float(np.mean([r["quad_iou"] for r in detected])), 4) if detected else None,
        "mean_line_f1": round(float(np.mean([r["line_f1"] for r in detected])), 4) if detected else None,
        "mean_line_f1_keypoints": round(float(np.mean([r["line_f1_keypoints"] for r in detected])), 4) if detected else None,
        "mean_line_f1_keypoints_oracle": round(float(np.mean([r["line_f1_keypoints_oracle"] for r in scored])), 4) if scored else None,
        "mean_line_f1_oracle": round(float(np.mean([r["line_f1_oracle"] for r in scored])), 4) if scored else None,
        "mean_runtime_s": round(float(np.mean([r["runtime_s"] for r in scored])), 3) if scored else None,
        "median_runtime_s": round(float(np.median([r["runtime_s"] for r in scored])), 3) if scored else None,
    }
    return summary


def save_examples(records: list[dict], dataset: Path, split: str, out_dir: Path,
                  count: int, pixels_per_metre: float) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scored = [r for r in records if not r["skipped"] and r["detected"]]
    successes = [r for r in scored if r["success"]]
    chosen = successes[:1] + [r for r in scored if not r["success"]][:1]
    chosen += [r for r in scored if r not in chosen][:max(0, count - len(chosen))]
    written = []
    for record in chosen:
        image_path = dataset / "images" / split / f"{record['frame']}.jpg"
        label_path = dataset / "labels" / split / f"{record['frame']}.txt"
        image = cv2.imread(str(image_path))
        truth = ground_truth(read_label(label_path), image.shape[:2])
        detection = detect.detect_court(image, pixels_per_metre=pixels_per_metre)
        gt_homography = geometry.homography_from_quads(
            truth, court.canvas_corner_points(pixels_per_metre))
        stem = f"real_{record['frame']}"
        # Only derived images are written: the overlay and the rectified view. The
        # dataset frame itself is never copied into the repository.
        overlay_path = out_dir / f"{stem}_detection.jpg"
        topdown_path = out_dir / f"{stem}_topdown.jpg"
        overlay = render.draw_detection(image, detection) if detection is not None else image.copy()
        for corner in truth:
            cv2.circle(overlay, (int(round(corner[0])), int(round(corner[1]))), 6,
                       (255, 0, 0), 2, cv2.LINE_AA)
        cv2.imwrite(str(overlay_path), overlay)
        topdown = render.render_topdown(image, gt_homography, pixels_per_metre)
        cv2.imwrite(str(topdown_path), render.draw_court_overlay(topdown, pixels_per_metre))
        written.extend(_display_path(p) for p in (overlay_path, topdown_path))
    return written


def _display_path(path: Path) -> str:
    """Path relative to the project when possible, absolute otherwise."""
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    image_dir = args.dataset / "images" / args.split
    label_dir = args.dataset / "labels" / args.split
    if not image_dir.is_dir() or not label_dir.is_dir():
        print(f"missing {image_dir} or {label_dir}", file=sys.stderr)
        return 2

    frames = select_frames(image_dir, args.clips, args.frames_per_clip)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "real_eval_cases.jsonl"
    records = []
    if args.resume and checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    done = {r["frame"] for r in records}
    todo = [p for p in frames if p.stem not in done]
    if args.limit is not None:
        todo = todo[:args.limit]

    for path in todo:
        record = run_case(path, label_dir / f"{path.stem}.txt",
                          args.tolerance, args.pixels_per_metre)
        records.append(record)
        with checkpoint.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if not args.quiet:
            status = "skip" if record["skipped"] else (
                "ok" if record.get("success") else ("miss" if record["detected"] else "none"))
            error = "-" if record["corner_error_px"] is None else f"{record['corner_error_px']:7.2f}"
            print(f"{record['frame']:24s} {status:4s} err {error} {record['runtime_s']}s")

    records.sort(key=lambda r: r["frame"])
    summary = summarise(records, args.tolerance)
    examples = save_examples(records, args.dataset, args.split, out_dir,
                             args.save_examples, args.pixels_per_metre)
    report = {
        "generated_by": "scripts/evaluate_real.py",
        "dataset": "Tennis Court Keypoints (Kaggle: zakariaelghazi/tennis-court-keypoint-detection)",
        "split": args.split,
        "selection": (f"{args.frames_per_clip} frames from each of the {args.clips} "
                      f"largest source clips, at fixed positions in each clip"),
        "tolerance_px": args.tolerance,
        "pixels_per_metre": args.pixels_per_metre,
        "ground_truth": "four annotated doubles-court corners (label indices 0-3)",
        "summary": summary,
        "cases_detail": records,
        "examples": examples,
    }
    (out_dir / "real_eval.json").write_text(json.dumps(report, indent=2))
    print()
    print(f"frames scored        {summary['frames_scored']} (skipped {summary['frames_skipped']})")
    print(f"detected             {summary['detected']}")
    print(f"successes (<={args.tolerance:g} px)  {summary['successes']}")
    print(f"corner error  mean   {summary['mean_corner_error_px']} px")
    print(f"              median {summary['median_corner_error_px']} px")
    print(f"quad IoU (mean)      {summary['mean_quad_iou']}")
    print(f"line F1 top-down     {summary['mean_line_f1']} (oracle {summary['mean_line_f1_oracle']})")
    print(f"line F1 keypoints    {summary['mean_line_f1_keypoints']} (oracle {summary['mean_line_f1_keypoints_oracle']})")
    print(f"runtime  mean        {summary['mean_runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

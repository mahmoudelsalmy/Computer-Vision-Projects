"""Measure counting accuracy against the hand-annotated ground truth.

The ground truth in ``data/annotations/counting_gt.csv`` records every vehicle
that crosses the counting line in the annotated clips, with the frame at which
its centroid left the band around the line. See ``docs/methodology.md`` for how
it was produced.

Two configurations are measured on the same annotations:

* ``plain``  - a fragment that reappears above the line is a new track and is
  not counted.
* ``stitched`` - a fragment that reappears above the line is stitched to a track
  retired below it within ``--stitch-window`` frames, and the crossing is
  counted once.

Both are matched to the annotations by frame: a counted event is a true positive
when an annotation falls within ``--tolerance`` frames of it, otherwise it is a
false positive. An annotation with no counted event nearby is a missed crossing.

A naive baseline runs on the same clips: consecutive frames are linked by
nearest-centre matching with no track identity at all, and every link that
straddles the line is counted.

Usage::

    python scripts/evaluate_counting.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from vehicle_counter.detector import DetectorConfig, ForegroundDetector  # noqa: E402
from vehicle_counter.pipeline import PipelineConfig, VideoProcessor  # noqa: E402

CLIP_DIR = os.path.join(ROOT, "data", "input", "highway_traffic", "video")


def load_gt(path: str) -> Dict[str, List[int]]:
    ground_truth: Dict[str, List[int]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            clip = row["clip"].strip()
            ground_truth.setdefault(clip, []).append(int(row["frame_crossed"]))
    for frames in ground_truth.values():
        frames.sort()
    return ground_truth


def find_clip(clip_id: str) -> str:
    if not os.path.isdir(CLIP_DIR):
        raise SystemExit(f"clip directory not found: {CLIP_DIR}")
    for name in sorted(os.listdir(CLIP_DIR)):
        if clip_id in name and name.lower().endswith(".avi"):
            return os.path.join(CLIP_DIR, name)
    raise SystemExit(f"no clip matching {clip_id!r} in {CLIP_DIR}")


def match_events(
    predicted: Sequence[int], expected: Sequence[int], tolerance: int
) -> Tuple[int, List[int], List[int]]:
    """Greedy one-to-one matching of predicted frames to annotated frames."""
    used = [False] * len(expected)
    true_positives = 0
    false_positives: List[int] = []
    for frame in sorted(predicted):
        best = None
        best_gap = tolerance + 1
        for index, target in enumerate(expected):
            if used[index]:
                continue
            gap = abs(frame - target)
            if gap <= tolerance and gap < best_gap:
                best, best_gap = index, gap
        if best is None:
            false_positives.append(frame)
        else:
            used[best] = True
            true_positives += 1
    missed = [target for index, target in enumerate(expected) if not used[index]]
    return true_positives, false_positives, missed


def naive_baseline(video: str, skip_frames: int, line_y: float, gate: float = 25.0) -> int:
    """Count line crossings with nearest-centre links and no track identity."""
    detector = ForegroundDetector(DetectorConfig())
    capture = cv2.VideoCapture(video)
    if not capture.isOpened():
        raise SystemExit(f"cannot open {video}")
    previous: List[Tuple[float, float]] = []
    counted = 0
    primed = False
    index = -1
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        index += 1
        if index < skip_frames:
            continue
        if not primed:
            detector.prime(frame)
            primed = True
        detections = detector.detect(frame)
        current = [d.centroid for d in detections]
        if previous and current:
            costs = np.array(
                [
                    [np.hypot(px - cx, py - cy) for (cx, cy) in current]
                    for (px, py) in previous
                ]
            )
            taken = set()
            for row in np.argsort(costs, axis=None):
                r, c = divmod(int(row), costs.shape[1])
                if c in taken or costs[r, c] > gate:
                    continue
                taken.add(c)
                if previous[r][1] > line_y >= current[c][1]:
                    counted += 1
        previous = current
    capture.release()
    return counted


def run_config(video: str, line: float, skip_frames: int, stitch_window: int):
    config = PipelineConfig(
        line_fraction=line,
        direction="up",
        skip_frames=skip_frames,
        draw=False,
        stitch_window=stitch_window,
    )
    summary = VideoProcessor(config).process(video)
    return summary, [int(event["frame"]) for event in summary["events"]]


def score(predicted: Sequence[int], expected: Sequence[int], tolerance: int) -> Dict[str, object]:
    tp, fps, missed = match_events(predicted, expected, tolerance)
    counted = len(predicted)
    return {
        "annotated": len(expected),
        "counted": counted,
        "true_positives": tp,
        "false_positives": len(fps),
        "missed": len(missed),
        "absolute_error": counted - len(expected),
        "percentage_error": round(100.0 * (counted - len(expected)) / len(expected), 1)
        if expected
        else 0.0,
        "precision": round(tp / counted, 3) if counted else 0.0,
        "recall": round(tp / len(expected), 3) if expected else 0.0,
        "counted_frames": list(predicted),
        "false_positive_frames": fps,
        "missed_frames": missed,
    }


def summarise(rows: List[Dict[str, object]], key: str) -> Dict[str, object]:
    annotated = sum(row[key]["annotated"] for row in rows)
    counted = sum(row[key]["counted"] for row in rows)
    tp = sum(row[key]["true_positives"] for row in rows)
    fp = sum(row[key]["false_positives"] for row in rows)
    missed = sum(row[key]["missed"] for row in rows)
    return {
        "annotated": annotated,
        "counted": counted,
        "true_positives": tp,
        "false_positives": fp,
        "missed": missed,
        "absolute_error": counted - annotated,
        "percentage_error": round(100.0 * (counted - annotated) / annotated, 1) if annotated else 0.0,
        "precision": round(tp / counted, 3) if counted else 0.0,
        "recall": round(tp / annotated, 3) if annotated else 0.0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gt", default=os.path.join(ROOT, "data", "annotations", "counting_gt.csv")
    )
    parser.add_argument(
        "--tolerance",
        type=int,
        default=5,
        help="frame tolerance for a match (5 frames = 0.5 s at this camera's 10 fps)",
    )
    parser.add_argument("--line", type=float, default=0.70, help="line as a fraction of height")
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument(
        "--stitch-window", type=int, default=10, help="frames for fragment stitching"
    )
    parser.add_argument(
        "--json", default=os.path.join(ROOT, "docs", "results", "counting_metrics.json")
    )
    args = parser.parse_args(argv)

    ground_truth = load_gt(args.gt)
    rows: List[Dict[str, object]] = []

    for clip_id in sorted(ground_truth):
        video = find_clip(clip_id)
        expected = ground_truth[clip_id]
        plain_summary, plain_frames = run_config(video, args.line, args.skip_frames, 0)
        stitched_summary, stitched_frames = run_config(
            video, args.line, args.skip_frames, args.stitch_window
        )
        baseline = naive_baseline(video, args.skip_frames, float(plain_summary["line_y"]))
        rows.append(
            {
                "clip": clip_id,
                "video": os.path.basename(video),
                "frames_processed": plain_summary["frames_processed"],
                "annotated_frames": expected,
                "plain": score(plain_frames, expected, args.tolerance),
                "stitched": score(stitched_frames, expected, args.tolerance),
                "stitched_events": sum(
                    1 for event in stitched_summary["events"] if event["stitched"]
                ),
                "naive_counted": baseline,
                "naive_absolute_error": baseline - len(expected),
            }
        )

    plain_total = summarise(rows, "plain")
    stitched_total = summarise(rows, "stitched")
    naive_total = sum(row["naive_counted"] for row in rows)

    sensitivity = {}
    for tolerance in (3, 5, 8):
        sensitivity[str(tolerance)] = {
            key: summarise(
                [
                    {
                        key: score(
                            row[key]["counted_frames"], row["annotated_frames"], tolerance
                        )
                    }
                    for row in rows
                ],
                key,
            )
            for key in ("plain", "stitched")
        }

    payload = {
        "tolerance_frames": args.tolerance,
        "line_fraction": args.line,
        "direction": "up",
        "skip_frames": args.skip_frames,
        "stitch_window": args.stitch_window,
        "clips": rows,
        "plain_total": plain_total,
        "stitched_total": stitched_total,
        "naive_total": naive_total,
        "tolerance_sensitivity": sensitivity,
    }
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    header = (
        f"{'clip':>8} {'frames':>6} {'gt':>4} | {'plain':>5} {'TP':>3} {'FP':>3} {'FN':>3} "
        f"{'err':>4} | {'stitch':>6} {'TP':>3} {'FP':>3} {'FN':>3} {'err':>4} | {'naive':>5}"
    )
    print(header)
    for row in rows:
        plain, stitched = row["plain"], row["stitched"]
        print(
            f"{row['clip']:>8} {row['frames_processed']:>6} {plain['annotated']:>4} | "
            f"{plain['counted']:>5} {plain['true_positives']:>3} {plain['false_positives']:>3} "
            f"{plain['missed']:>3} {plain['absolute_error']:>4} | "
            f"{stitched['counted']:>6} {stitched['true_positives']:>3} "
            f"{stitched['false_positives']:>3} {stitched['missed']:>3} "
            f"{stitched['absolute_error']:>4} | {row['naive_counted']:>5}"
        )
    for label, total in (("plain", plain_total), ("stitched", stitched_total)):
        print(
            f"{label:>8} {'':>6} {total['annotated']:>4} | {total['counted']:>5} "
            f"{total['true_positives']:>3} {total['false_positives']:>3} {total['missed']:>3} "
            f"{total['absolute_error']:>4} | precision {total['precision']:.3f} "
            f"recall {total['recall']:.3f} error {total['percentage_error']:+.1f}%"
        )
    print(
        f"naive baseline: {naive_total} counted vs {plain_total['annotated']} annotated "
        f"({naive_total - plain_total['annotated']:+d})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

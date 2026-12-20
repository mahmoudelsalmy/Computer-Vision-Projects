"""Measure counting accuracy against the hand-annotated ground truth.

The ground truth in ``data/annotations/counting_gt.csv`` records every vehicle
that crosses the counting line in the annotated clips, with the frame at which
its centroid left the band around the line. See ``docs/methodology.md`` for how
it was produced.

This script runs the pipeline over each annotated clip and matches the counted
events to the annotations by frame. A counted event is a true positive when an
annotation falls within ``--tolerance`` frames of it; otherwise it is a false
positive. An annotation with no counted event nearby is a missed crossing.

It also runs a naive baseline on the same clips: consecutive frames are linked
by nearest-centre matching with no track identity at all, and every link that
straddles the line is counted. That is the behaviour a plain centroid set
produces on this footage, and it shows what the tracking stage buys.

Usage::

    python scripts/evaluate_counting.py
    python scripts/evaluate_counting.py --tolerance 3 --json docs/results/counting_metrics.json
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
    parser.add_argument("--baseline", action="store_true", help="also run the naive baseline")
    parser.add_argument(
        "--json", default=os.path.join(ROOT, "docs", "results", "counting_metrics.json")
    )
    args = parser.parse_args(argv)

    ground_truth = load_gt(args.gt)
    rows: List[Dict[str, object]] = []
    totals = {
        "annotated": 0,
        "counted": 0,
        "true_positives": 0,
        "false_positives": 0,
        "missed": 0,
        "baseline": 0,
    }

    for clip_id in sorted(ground_truth):
        video = find_clip(clip_id)
        config = PipelineConfig(
            line_fraction=args.line,
            direction="up",
            skip_frames=args.skip_frames,
            draw=False,
        )
        summary = VideoProcessor(config).process(video)
        predicted = [int(event["frame"]) for event in summary["events"]]
        expected = ground_truth[clip_id]
        tp, fps, missed = match_events(predicted, expected, args.tolerance)
        baseline = naive_baseline(video, args.skip_frames, float(summary["line_y"]))
        counted = len(predicted)
        row = {
            "clip": clip_id,
            "video": os.path.basename(video),
            "frames_processed": summary["frames_processed"],
            "annotated": len(expected),
            "counted": counted,
            "true_positives": tp,
            "false_positives": len(fps),
            "missed": len(missed),
            "absolute_error": counted - len(expected),
            "percentage_error": round(
                100.0 * (counted - len(expected)) / len(expected), 1
            ),
            "precision": round(tp / counted, 3) if counted else 0.0,
            "recall": round(tp / len(expected), 3) if expected else 0.0,
            "baseline_counted": baseline,
            "baseline_absolute_error": baseline - len(expected),
            "counted_frames": predicted,
            "annotated_frames": expected,
            "false_positive_frames": fps,
            "missed_frames": missed,
        }
        rows.append(row)
        totals["annotated"] += len(expected)
        totals["counted"] += counted
        totals["true_positives"] += tp
        totals["false_positives"] += len(fps)
        totals["missed"] += len(missed)
        totals["baseline"] += baseline

    overall = {
        "annotated": totals["annotated"],
        "counted": totals["counted"],
        "true_positives": totals["true_positives"],
        "false_positives": totals["false_positives"],
        "missed": totals["missed"],
        "absolute_error": totals["counted"] - totals["annotated"],
        "percentage_error": round(
            100.0 * (totals["counted"] - totals["annotated"]) / totals["annotated"], 1
        ),
        "precision": round(totals["true_positives"] / totals["counted"], 3)
        if totals["counted"]
        else 0.0,
        "recall": round(totals["true_positives"] / totals["annotated"], 3)
        if totals["annotated"]
        else 0.0,
        "baseline_counted": totals["baseline"],
        "baseline_absolute_error": totals["baseline"] - totals["annotated"],
        "baseline_percentage_error": round(
            100.0 * (totals["baseline"] - totals["annotated"]) / totals["annotated"], 1
        ),
    }

    sensitivity = {}
    for tolerance in (3, 5, 8):
        per_clip = []
        for row in rows:
            tp, fps, missed = match_events(
                row["counted_frames"], row["annotated_frames"], tolerance
            )
            per_clip.append(
                {
                    "clip": row["clip"],
                    "true_positives": tp,
                    "false_positives": len(fps),
                    "missed": len(missed),
                }
            )
        sensitivity[str(tolerance)] = {
            "clips": per_clip,
            "true_positives": sum(c["true_positives"] for c in per_clip),
            "false_positives": sum(c["false_positives"] for c in per_clip),
            "missed": sum(c["missed"] for c in per_clip),
        }

    payload = {
        "tolerance_frames": args.tolerance,
        "tolerance_sensitivity": sensitivity,
        "line_fraction": args.line,
        "direction": "up",
        "skip_frames": args.skip_frames,
        "clips": rows,
        "overall": overall,
    }
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    header = (
        f"{'clip':>8} {'frames':>6} {'gt':>4} {'counted':>7} {'TP':>3} {'FP':>3} "
        f"{'FN':>3} {'err':>5} {'err%':>6} {'P':>5} {'R':>5} {'naive':>6}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['clip']:>8} {row['frames_processed']:>6} {row['annotated']:>4} "
            f"{row['counted']:>7} {row['true_positives']:>3} {row['false_positives']:>3} "
            f"{row['missed']:>3} {row['absolute_error']:>5} {row['percentage_error']:>6} "
            f"{row['precision']:>5} {row['recall']:>5} {row['baseline_counted']:>6}"
        )
    print(
        f"{'total':>8} {'':>6} {overall['annotated']:>4} {overall['counted']:>7} "
        f"{overall['true_positives']:>3} {overall['false_positives']:>3} "
        f"{overall['missed']:>3} {overall['absolute_error']:>5} "
        f"{overall['percentage_error']:>6} {overall['precision']:>5} "
        f"{overall['recall']:>5} {overall['baseline_counted']:>6}"
    )
    print(
        f"naive baseline: {overall['baseline_counted']} counted vs {overall['annotated']} "
        f"annotated ({overall['baseline_absolute_error']:+d}, "
        f"{overall['baseline_percentage_error']:+.1f}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

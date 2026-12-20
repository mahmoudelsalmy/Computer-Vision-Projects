"""Extract one crop per tracked vehicle, for classification labelling.

Each confirmed track contributes a single crop: the frame in which the track
was largest, which is the frame closest to the camera and therefore the
clearest view of the vehicle. The crops are written to an uncommitted working
directory together with ``index.csv``; ``data/annotations/crop_labels.csv``
holds the labels that a human assigns to those crops.

Usage::

    python scripts/extract_crops.py data/input/highway_traffic/video/*.avi \
        --out data/crops --line 0.70 --direction up
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vehicle_counter.classifier import crop_vehicle  # noqa: E402
from vehicle_counter.counter import LineCrossingCounter  # noqa: E402
from vehicle_counter.detector import DetectorConfig, ForegroundDetector  # noqa: E402
from vehicle_counter.tracker import Tracker, TrackerConfig  # noqa: E402


def extract_clip(
    clip_path: Path,
    out_dir: Path,
    line_fraction: float,
    direction: str,
    min_frames: int,
    min_area: float,
    skip_frames: int,
) -> List[Dict[str, object]]:
    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        raise IOError(f"cannot open {clip_path}")
    detector = ForegroundDetector(DetectorConfig())
    tracker = Tracker(TrackerConfig())
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 240
    counter = LineCrossingCounter(round(height * line_fraction), direction)

    best: Dict[int, Dict[str, object]] = {}
    frame_index = -1
    primed = False
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        frame_index += 1
        if frame_index < skip_frames:
            continue
        if not primed:
            detector.prime(frame)
            primed = True
        detections = detector.detect(frame)
        if detector.is_warming_up():
            detections = []
        tracks = tracker.update(detections, frame_index=frame_index)
        active = [t for t in tracks if t.confirmed and t.time_since_update == 0]
        counter.update(active, frame_index=frame_index, timestamp=frame_index / 10.0)
        for track in active:
            area = track.bbox[2] * track.bbox[3]
            entry = best.get(track.track_id)
            if entry is None or area > entry["area"]:
                best[track.track_id] = {
                    "area": area,
                    "frame": frame_index,
                    "bbox": tuple(float(v) for v in track.bbox),
                    "frames_seen": len(track.history),
                    "image": frame.copy(),
                }
    capture.release()

    crossed_ids = {event.track_id for event in counter.events}
    rows: List[Dict[str, object]] = []
    for track_id, entry in sorted(best.items()):
        if entry["frames_seen"] < min_frames or entry["area"] < min_area:
            continue
        frame = entry["image"]
        try:
            crop = crop_vehicle(frame, entry["bbox"])
        except ValueError:
            continue
        x, y, w, h = entry["bbox"]
        row = {
            "clip": clip_path.stem,
            "track_id": track_id,
            "frame": entry["frame"],
            "x": round(x, 1),
            "y": round(y, 1),
            "w": round(w, 1),
            "h": round(h, 1),
            "area": int(entry["area"]),
            "frames_seen": entry["frames_seen"],
            "crossed": int(track_id in crossed_ids),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        row["crop_id"] = f"{clip_path.stem}_t{track_id:04d}"
        cv2.imwrite(str(out_dir / f"{row['crop_id']}.png"), crop)
        rows.append(row)
    return rows


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", help="video files to process")
    parser.add_argument("--out", default="data/crops", help="crop output directory")
    parser.add_argument("--index", default=None, help="index CSV path (default <out>/index.csv)")
    parser.add_argument("--line", type=float, default=0.70, help="counting line fraction")
    parser.add_argument("--direction", choices=("down", "up", "both"), default="up")
    parser.add_argument("--min-frames", type=int, default=5,
                        help="minimum frames a track must be visible")
    parser.add_argument("--min-area", type=float, default=200.0,
                        help="minimum box area in pixels")
    parser.add_argument("--skip-frames", type=int, default=1,
                        help="frames to drop at the start of each clip")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    all_rows: List[Dict[str, object]] = []
    for clip in args.clips:
        try:
            rows = extract_clip(
                Path(clip), out_dir, args.line, args.direction,
                args.min_frames, args.min_area, args.skip_frames,
            )
        except IOError as exc:
            print(f"warning: {exc}", file=sys.stderr)
            continue
        all_rows.extend(rows)
        print(f"{Path(clip).stem}: {len(rows)} crops")

    index_path = Path(args.index) if args.index else out_dir / "index.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["crop_id", "clip", "track_id", "frame", "x", "y", "w", "h",
                  "area", "frames_seen", "crossed"]
    with open(index_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)
    print(f"wrote {len(all_rows)} crops and {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

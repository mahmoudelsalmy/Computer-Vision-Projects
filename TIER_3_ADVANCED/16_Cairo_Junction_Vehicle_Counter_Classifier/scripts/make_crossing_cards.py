"""Render one verification card per crossing candidate, for manual annotation.

A "candidate" is any track that either crossed the counting line in the current
pipeline, or came within ``--margin`` pixels of it without being counted. Each
card shows four unannotated crops of the same region around the vehicle, taken
before, at and after its closest approach to the line, so a human can decide
whether a vehicle really crossed. The crops are taken from the raw frames: no
detection box is drawn, so the judgement is about the footage, not about the
detector's opinion.

This is the tool used to build ``data/annotations/counting_gt.csv``.

Usage::

    python scripts/make_crossing_cards.py data/input/highway_traffic/video/clip.avi \
        --line-px 168 --out data/annotation_cards/clip
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vehicle_counter.counter import LineCrossingCounter  # noqa: E402
from vehicle_counter.detector import DetectorConfig, ForegroundDetector  # noqa: E402
from vehicle_counter.tracker import Tracker, TrackerConfig  # noqa: E402

CROP_W, CROP_H = 120, 100
SCALE = 3
CARDS_PER_IMAGE = 4


def collect_tracks(clip: str, line_y: float, direction: str, skip_frames: int) -> Tuple[List[Dict], List[np.ndarray], float]:
    capture = cv2.VideoCapture(clip)
    if not capture.isOpened():
        raise IOError(f"cannot open {clip}")
    detector = ForegroundDetector(DetectorConfig())
    tracker = Tracker(TrackerConfig())
    counter = LineCrossingCounter(line_y, direction)
    frames: List[np.ndarray] = []
    tracks: Dict[int, Dict] = {}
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
        frames.append(frame)
        detections = detector.detect(frame)
        if detector.is_warming_up():
            detections = []
        live = tracker.update(detections, frame_index=frame_index)
        active = [t for t in live if t.confirmed and t.time_since_update == 0]
        counter.update(active, frame_index=frame_index, timestamp=frame_index / 10.0)
        for track in active:
            entry = tracks.setdefault(
                track.track_id,
                {"track_id": track.track_id, "samples": [], "counted": False},
            )
            entry["samples"].append((frame_index, tuple(track.bbox)))
    capture.release()
    counted = {event.track_id for event in counter.events}
    for track_id, entry in tracks.items():
        entry["counted"] = track_id in counted
    return list(tracks.values()), frames, counter.total


def build_card(frames: List[np.ndarray], samples: List[Tuple[int, Tuple[float, float, float, float]]],
               line_y: float, offset: int) -> Tuple[np.ndarray, Dict]:
    """Four crops around the sample closest to the line, with the line drawn."""
    best = min(samples, key=lambda s: abs(s[1][1] + s[1][3] / 2.0 - line_y))
    centre_frame, bbox = best
    cx = bbox[0] + bbox[2] / 2.0
    cy = bbox[1] + bbox[3] / 2.0
    wanted = [centre_frame - 8, centre_frame - 4, centre_frame, centre_frame + 4]
    tiles = []
    for frame_no in wanted:
        index = frame_no - offset
        if 0 <= index < len(frames):
            frame = frames[index]
            h, w = frame.shape[:2]
            x0 = int(np.clip(cx - CROP_W / 2, 0, max(0, w - CROP_W)))
            y0 = int(np.clip(cy - CROP_H / 2, 0, max(0, h - CROP_H)))
            crop = frame[y0:y0 + CROP_H, x0:x0 + CROP_W].copy()
            ly = int((line_y - y0) * SCALE)
            tile = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
            cv2.line(tile, (0, ly), (tile.shape[1], ly), (0, 0, 255), 2)
            cv2.putText(tile, f"f{frame_no}", (4, 16), 0, 0.5, (0, 255, 255), 1)
            # crosshair on the tracked vehicle: helps identify which object the
            # card is about without drawing a box that would imply agreement.
            mx = int((cx - x0) * SCALE)
            my = int((cy - y0) * SCALE)
            cv2.drawMarker(tile, (mx, my), (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
        else:
            tile = np.zeros((CROP_H * SCALE, CROP_W * SCALE, 3), np.uint8)
        tiles.append(tile)
    card = np.hstack(tiles)
    return card, {"centre_frame": centre_frame, "cx": cx, "cy": cy}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--line-px", type=float, default=168.0)
    parser.add_argument("--direction", choices=("down", "up", "both"), default="up")
    parser.add_argument("--margin", type=float, default=18.0,
                        help="also render tracks that came this close to the line")
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument("--out", default=None, help="output directory")
    args = parser.parse_args(argv)

    clip_path = Path(args.clip)
    out_dir = Path(args.out) if args.out else Path("data/annotation_cards") / clip_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks, frames, counted = collect_tracks(
        str(clip_path), args.line_px, args.direction, args.skip_frames
    )
    offset = args.skip_frames

    candidates = []
    for entry in tracks:
        distances = [abs(bbox[1] + bbox[3] / 2.0 - args.line_px) for _, bbox in entry["samples"]]
        closest = min(distances) if distances else 1e9
        if entry["counted"] or closest <= args.margin:
            entry["closest"] = closest
            entry["frames_seen"] = len(entry["samples"])
            candidates.append(entry)
    candidates.sort(key=lambda e: (not e["counted"], e["track_id"]))

    rows = []
    for position, entry in enumerate(candidates):
        card, info = build_card(frames, entry["samples"], args.line_px, offset)
        header = (
            f"track {entry['track_id']}  counted={int(entry['counted'])}  "
            f"closest={entry['closest']:.1f}px  frames={entry['frames_seen']}"
        )
        header_bar = np.full((28, card.shape[1], 3), 245, np.uint8)
        cv2.putText(header_bar, header, (5, 20), 0, 0.55, (0, 0, 0), 1)
        card = np.vstack([header_bar, card])
        rows.append((position, entry, card))
        rows_index = position

    cards_per_image = CARDS_PER_IMAGE
    images = 0
    for start in range(0, len(rows), cards_per_image):
        chunk = rows[start:start + cards_per_image]
        image = np.vstack([card for _, _, card in chunk])
        path = out_dir / f"cards_{images + 1:02d}.png"
        cv2.imwrite(str(path), image)
        images += 1

    index_path = out_dir / "cards.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["card", "track_id", "counted", "closest_px", "frames_seen"])
        for position, entry, _ in rows:
            writer.writerow([position + 1, entry["track_id"], int(entry["counted"]),
                             round(entry["closest"], 1), entry["frames_seen"]])
    print(f"{len(candidates)} candidates, {images} card images -> {out_dir}")
    print(f"pipeline counted {counted} crossings in this clip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

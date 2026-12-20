"""Render a frame strip around the counting line, for hand annotation.

The counting ground truth in ``data/annotations/counting_gt.csv`` was produced by
looking at these strips: every frame of a clip contributes one cell showing the
band of pixels around the counting line, with the frame number and the line
drawn on it. A vehicle that enters the band from below and leaves it above is
one counted crossing, and the frame number of the cell where it leaves tells
when it happened. Because the band is only ~50 px tall, a vehicle stays in it
for about 10 frames at this camera's speed, so a strip sampled every second
frame cannot miss one.

Usage::

    python scripts/make_line_strip.py --video clip.avi --line-px 168 --out-dir out/
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List

import cv2
import numpy as np


def build_strip(
    video: str,
    line_y: float,
    band: int,
    step: int,
    cols: int,
    rows: int,
    scale: float,
    skip_frames: int,
) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    frames: List[np.ndarray] = []
    index = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        if index < skip_frames:
            continue
        if (index - skip_frames) % step:
            continue
        height = frame.shape[0]
        top = int(max(0, line_y - band))
        bottom = int(min(height, line_y + band))
        cell = frame[top:bottom].copy()
        local = int(round(line_y)) - top
        cv2.line(cell, (0, local), (cell.shape[1] - 1, local), (0, 0, 255), 1)
        cv2.putText(
            cell,
            f"f{index}",
            (3, 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if scale != 1.0:
            cell = cv2.resize(
                cell,
                (int(cell.shape[1] * scale), int(cell.shape[0] * scale)),
                interpolation=cv2.INTER_NEAREST,
            )
        frames.append(cell)
    cap.release()

    pages: List[np.ndarray] = []
    per_page = cols * rows
    for start in range(0, len(frames), per_page):
        chunk = frames[start : start + per_page]
        cell_h, cell_w = chunk[0].shape[:2]
        page = np.full((rows * cell_h, cols * cell_w, 3), 30, dtype=np.uint8)
        for position, cell in enumerate(chunk):
            r, c = divmod(position, cols)
            page[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = cell
        pages.append(page)
    return pages


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--line-px", type=float, default=168.0)
    parser.add_argument("--band", type=int, default=26, help="pixels above and below the line")
    parser.add_argument("--step", type=int, default=2, help="sample every n-th frame")
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    pages = build_strip(
        args.video,
        args.line_px,
        args.band,
        args.step,
        args.cols,
        args.rows,
        args.scale,
        args.skip_frames,
    )
    if not pages:
        raise SystemExit("no frames read")
    for number, page in enumerate(pages, start=1):
        path = os.path.join(args.out_dir, f"strip_{number:02d}.png")
        cv2.imwrite(path, page)
        print(f"{path} {page.shape[1]}x{page.shape[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

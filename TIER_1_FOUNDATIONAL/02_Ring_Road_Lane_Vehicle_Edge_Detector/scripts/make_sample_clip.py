"""Render a short synthetic traffic clip so the documented command runs as written.

The project ships no footage: the README asks for the user's own clip and
``python src/main.py data/input/clip.mp4`` therefore fails on a fresh clone. This
script renders a few seconds of a lane scene with two vehicles using the same
renderer the vehicle benchmark uses, and writes ``data/input/clip.mp4`` at
640x360. It is synthetic motion on a synthetic road: it exercises the pipeline,
it is not a road measurement, and the README says so at the command.

Usage::

    python scripts/make_sample_clip.py
    python scripts/make_sample_clip.py --frames 90 --out data/input/clip.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import benchmark_vehicles as bench  # noqa: E402


def render_clip(frames: int, seed: int) -> list[np.ndarray]:
    """Frames of one lane scene with two vehicles, one approaching each frame."""
    rng = np.random.default_rng(seed)
    scene = bench.sample_traffic_scene(rng, "two")
    clip = []
    for index in range(frames):
        # Move both vehicles towards the camera so the scene is not static.
        for vehicle in scene.vehicles:
            vehicle.range_m = max(6.0, vehicle.range_m - 0.06)
        frame = bench.render_traffic_scene(rng, scene)
        clip.append(frame)
    return clip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "data" / "input" / "clip.mp4")
    args = parser.parse_args()

    if args.frames < 2:
        parser.error("--frames must be at least 2")

    clip = render_clip(args.frames, args.seed)
    height, width = clip[0].shape[:2]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"could not open a writer for {args.out}")
    try:
        for frame in clip:
            writer.write(frame)
    finally:
        writer.release()
    print(f"wrote {args.out} ({args.frames} frames, {width}x{height}, synthetic)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

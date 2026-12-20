#!/usr/bin/env python3
"""Render the example frames committed under ``docs/results``.

The frames are synthetic renders from ``ar_exhibit.synthetic``: markers are
placed at known poses, so the input frame and the anchored overlay can be
compared directly. The overlay is produced by the real pipeline (detect ->
solvePnP -> project the panel), using the committed sample calibration, so the
images show what the code in ``src`` actually draws.

Usage:
    python scripts/make_examples.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ar_exhibit.calibration import CameraIntrinsics  # noqa: E402
from ar_exhibit.markers import MarkerDetector  # noqa: E402
from ar_exhibit.overlay import DEFAULT_CONTENT, render_overlay  # noqa: E402
from ar_exhibit.pose import estimate_poses  # noqa: E402
from ar_exhibit.synthetic import (  # noqa: E402
    MarkerPlacement,
    SyntheticCamera,
    pose_facing_camera,
    render_scene,
)

SEED = 20261220
MARKER_LENGTH = 0.15
# The example frames are illustrations, so they use milder sensor noise than the
# benchmark, which is deliberately harsher.
EXAMPLE_NOISE_SIGMA = 1.0
EXAMPLE_BLUR_SIGMA = 0.5
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FOCAL_PX = 920.0

# Three markers spread across a wall, as a visitor would see them.
SCENE = {
    0: {"distance": 1.00, "yaw": 8.0, "roll": 2.0, "centre": (-0.337, -0.02)},
    1: {"distance": 0.85, "yaw": -6.0, "roll": -1.0, "centre": (0.0, 0.06)},
    2: {"distance": 1.10, "yaw": -18.0, "roll": 1.0, "centre": (0.371, -0.02)},
}

# One marker seen from four viewpoints, to show the panel following the pose.
POSE_RESPONSE = [
    {"distance": 1.2, "yaw": 0.0, "roll": 0.0},
    {"distance": 0.9, "yaw": 40.0, "roll": 0.0},
    {"distance": 1.6, "yaw": -35.0, "roll": 0.0},
    {"distance": 2.4, "yaw": 15.0, "roll": 12.0},
]


def _save(path: Path, image: np.ndarray, scale: float = 1.0) -> None:
    if scale != 1.0:
        image = cv2.resize(
            image,
            (int(round(image.shape[1] * scale)), int(round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise RuntimeError(f"could not write {path}")
    print(f"wrote {path} ({path.stat().st_size // 1024} kB)")


def _scene_frame(camera: SyntheticCamera) -> np.ndarray:
    placements = [
        MarkerPlacement(
            marker_id,
            *pose_facing_camera(
                spec["distance"],
                yaw_deg=spec["yaw"],
                roll_deg=spec["roll"],
                center=spec["centre"],
            ),
        )
        for marker_id, spec in SCENE.items()
    ]
    return render_scene(
        placements,
        camera,
        marker_length=MARKER_LENGTH,
        seed=SEED,
        noise_sigma=EXAMPLE_NOISE_SIGMA,
        blur_sigma=EXAMPLE_BLUR_SIGMA,
    )


def _overlay(
    frame: np.ndarray, intrinsics: CameraIntrinsics, detector: MarkerDetector
) -> np.ndarray:
    detections = detector.detect(frame)
    poses = estimate_poses(detections, intrinsics, MARKER_LENGTH)
    return render_overlay(frame, poses, DEFAULT_CONTENT, intrinsics, MARKER_LENGTH)


def _tile(images: list[np.ndarray], columns: int, gap: int = 8) -> np.ndarray:
    rows = []
    for start in range(0, len(images), columns):
        chunk = images[start : start + columns]
        while len(chunk) < columns:
            chunk.append(np.full_like(chunk[0], 245))
        rows.append(np.hstack([np.pad(image, ((0, 0), (0, gap), (0, 0))) for image in chunk]))
    return np.vstack([np.pad(row, ((0, gap), (0, 0), (0, 0))) for row in rows])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "docs" / "results")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=PROJECT_ROOT / "data" / "calibration" / "sample_calibration.json",
    )
    args = parser.parse_args(argv)

    camera = SyntheticCamera.default(CAMERA_WIDTH, CAMERA_HEIGHT, FOCAL_PX)
    intrinsics = CameraIntrinsics.load(args.calibration)
    detector = MarkerDetector()

    frame = _scene_frame(camera)
    _save(args.output_dir / "01_input_frame.png", frame, scale=0.75)

    overlay = _overlay(frame, intrinsics, detector)
    _save(args.output_dir / "02_anchored_overlay.png", overlay, scale=0.75)

    tiles = []
    for spec in POSE_RESPONSE:
        placement = MarkerPlacement(
            1, *pose_facing_camera(spec["distance"], yaw_deg=spec["yaw"], roll_deg=spec["roll"])
        )
        single = render_scene(
            [placement],
            camera,
            marker_length=MARKER_LENGTH,
            seed=SEED + 1,
            noise_sigma=EXAMPLE_NOISE_SIGMA,
            blur_sigma=EXAMPLE_BLUR_SIGMA,
        )
        tiles.append(_overlay(single, intrinsics, detector))
    _save(args.output_dir / "03_pose_response.png", _tile(tiles, columns=2), scale=0.5)

    views_dir = PROJECT_ROOT / "data" / "calibration" / "views"
    if views_dir.is_dir():
        names = sorted(views_dir.glob("*.png"))[:6]
        if names:
            views = [cv2.imread(str(name)) for name in names]
            _save(args.output_dir / "04_calibration_views.png", _tile(views, columns=3), scale=0.35)
    else:
        print(f"skipped calibration view montage: {views_dir} does not exist")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

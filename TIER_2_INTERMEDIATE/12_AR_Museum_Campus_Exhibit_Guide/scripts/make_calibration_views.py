#!/usr/bin/env python3
"""Render the synthetic chessboard views used for the sample calibration.

The committed sample calibration in ``data/calibration/sample_calibration.json``
is produced from these views. They are rendered from a camera whose intrinsics
are known exactly, so the calibration can be checked against the truth instead
of being taken on trust. That check is reported in ``docs/calibration.md``; it
measures how well the calibration routine recovers a known camera, it does not
replace calibrating a physical camera.

Usage:
    python scripts/make_calibration_views.py
    python scripts/make_calibration_views.py --output data/calibration/views
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ar_exhibit.synthetic import (  # noqa: E402
    SyntheticCamera,
    pose_facing_camera,
    render_checkerboard_view,
)

SEED = 20261220
NUM_VIEWS = 15
BOARD_COLS = 9
BOARD_ROWS = 6
SQUARE_SIZE_M = 0.025
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FOCAL_PX = 920.0


def build_poses() -> list[tuple[np.ndarray, np.ndarray]]:
    """A fixed set of board poses covering distance, tilt and image position."""
    generator = np.random.default_rng(SEED)
    board_half_width = (BOARD_COLS + 1) * SQUARE_SIZE_M / 2.0
    poses = []
    for _ in range(NUM_VIEWS):
        distance = float(generator.uniform(0.35, 0.95))
        yaw = float(generator.uniform(-35.0, 35.0))
        pitch = float(generator.uniform(-25.0, 25.0))
        roll = float(generator.uniform(-12.0, 12.0))

        half_frame_width = distance * (CAMERA_WIDTH / 2.0) / FOCAL_PX
        usable = max(0.0, half_frame_width - board_half_width - 0.02)
        centre_x = float(generator.uniform(-1.0, 1.0) * usable)
        centre_y = float(generator.uniform(-0.5, 0.5) * usable)
        rvec, tvec = pose_facing_camera(
            distance, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll, center=(centre_x, centre_y)
        )
        poses.append((rvec, tvec))
    return poses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data" / "calibration" / "views"
    )
    parser.add_argument(
        "--truth",
        type=Path,
        default=PROJECT_ROOT / "data" / "calibration" / "synthetic_camera.json",
        help="where to write the camera used to render the views",
    )
    args = parser.parse_args(argv)

    camera = SyntheticCamera.default(CAMERA_WIDTH, CAMERA_HEIGHT, FOCAL_PX)
    args.output.mkdir(parents=True, exist_ok=True)

    written = 0
    for index, (rvec, tvec) in enumerate(build_poses()):
        image = render_checkerboard_view(
            camera,
            rvec,
            tvec,
            board_cols=BOARD_COLS,
            board_rows=BOARD_ROWS,
            square_size=SQUARE_SIZE_M,
            seed=SEED + index,
        )
        path = args.output / f"view_{index:02d}.png"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
            raise RuntimeError(f"could not write {path}")
        written += 1

    truth = camera.intrinsics()
    args.truth.parent.mkdir(parents=True, exist_ok=True)
    args.truth.write_text(
        json.dumps(
            {
                "note": "Camera used to render the synthetic calibration views.",
                "seed": SEED,
                "board_cols": BOARD_COLS,
                "board_rows": BOARD_ROWS,
                "square_size_m": SQUARE_SIZE_M,
                **truth.to_dict(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"wrote {written} views to {args.output}")
    print(f"wrote the rendering camera to {args.truth}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Calibrate the camera from a directory of chessboard views.

Usage:
    python scripts/calibrate.py data/calibration/views \
        --output data/calibration/sample_calibration.json

Reproduces the committed sample calibration. When a rendering camera is
available (``data/calibration/synthetic_camera.json``) the recovered intrinsics
are also compared against it, which is how the calibration accuracy reported in
``docs/calibration.md`` is obtained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ar_exhibit.calibration import (  # noqa: E402
    CameraIntrinsics,
    calibrate_from_files,
    list_view_files,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("views", type=Path, nargs="?", default=PROJECT_ROOT / "data" / "calibration" / "views")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "calibration" / "sample_calibration.json",
    )
    parser.add_argument("--cols", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square-size", type=float, default=0.025)
    parser.add_argument("--min-views", type=int, default=6)
    parser.add_argument(
        "--reference",
        type=Path,
        default=PROJECT_ROOT / "data" / "calibration" / "synthetic_camera.json",
        help="optional known camera to compare the estimate against",
    )
    args = parser.parse_args(argv)

    paths = list_view_files(args.views)
    intrinsics = calibrate_from_files(paths, args.cols, args.rows, args.square_size, args.min_views)
    output = intrinsics.save(args.output)

    print(f"views on disk: {len(paths)}")
    print(f"views used: {intrinsics.num_views}")
    print(f"image size: {intrinsics.width}x{intrinsics.height}")
    print(f"fx, fy: {intrinsics.camera_matrix[0, 0]:.2f}, {intrinsics.camera_matrix[1, 1]:.2f}")
    print(f"cx, cy: {intrinsics.camera_matrix[0, 2]:.2f}, {intrinsics.camera_matrix[1, 2]:.2f}")
    print("distortion (k1, k2, p1, p2, k3): " + ", ".join(f"{value:+.5f}" for value in intrinsics.dist_coeffs))
    print(f"RMS reprojection error: {intrinsics.rms_reprojection_error:.4f} px")
    print(f"saved {output}")

    if args.reference.is_file():
        reference = CameraIntrinsics.from_dict(json.loads(args.reference.read_text(encoding="utf-8")))
        for row, axis in ((0, "x"), (1, "y")):
            estimated_focal = intrinsics.camera_matrix[row, row]
            true_focal = reference.camera_matrix[row, row]
            error = 100.0 * (estimated_focal - true_focal) / true_focal
            print(f"f{axis} error vs known camera: {error:+.2f}%")
        principal_error = np.linalg.norm(
            intrinsics.camera_matrix[:2, 2] - reference.camera_matrix[:2, 2]
        )
        print(f"principal point offset vs known camera: {principal_error:.2f} px")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

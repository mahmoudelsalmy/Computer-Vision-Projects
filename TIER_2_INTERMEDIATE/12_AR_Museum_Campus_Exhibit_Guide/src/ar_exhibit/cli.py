"""Command line interface for the marker-anchored exhibit guide."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .calibration import (
    CameraIntrinsics,
    calibrate_from_files,
    list_view_files,
)
from .markers import MarkerDetector
from .realcheck import KNOWN_DICTIONARIES, list_images
from .overlay import DEFAULT_CONTENT, ExhibitContent, load_content, render_overlay
from .pose import PoseEstimationError, estimate_marker_pose, estimate_poses

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ar-exhibit",
        description=(
            "Detect ArUco exhibit markers, estimate their pose and draw exhibit "
            "content anchored to each marker."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    calibrate = subparsers.add_parser(
        "calibrate", help="estimate camera intrinsics from a directory of chessboard views"
    )
    calibrate.add_argument("views", type=Path, help="directory of chessboard images")
    calibrate.add_argument(
        "--output", type=Path, default=Path("data/calibration/camera.json"), help="output JSON path"
    )
    calibrate.add_argument("--cols", type=int, default=9, help="inner corners per row")
    calibrate.add_argument("--rows", type=int, default=6, help="inner corners per column")
    calibrate.add_argument("--square-size", type=float, default=0.025, help="square size in metres")
    calibrate.add_argument("--min-views", type=int, default=6, help="minimum usable views")
    calibrate.set_defaults(handler=_handle_calibrate)

    detect = subparsers.add_parser(
        "detect", help="report detected markers in one image, or in every image in a directory"
    )
    detect.add_argument("image", type=Path, help="an image file, or a directory of images")
    detect.add_argument("--dictionary", default="DICT_4X4_50")
    detect.add_argument(
        "--recursive", action="store_true", help="in directory mode, also look in subdirectories"
    )
    detect.add_argument("--json", action="store_true", help="print JSON instead of a table")
    detect.set_defaults(handler=_handle_detect)

    pose = subparsers.add_parser("pose", help="estimate marker poses in one image")
    pose.add_argument("image", type=Path)
    pose.add_argument("--calibration", type=Path, required=True)
    pose.add_argument("--marker-length", type=float, default=0.15, help="marker side in metres")
    pose.add_argument("--dictionary", default="DICT_4X4_50")
    pose.set_defaults(handler=_handle_pose)

    overlay = subparsers.add_parser(
        "overlay", help="draw anchored exhibit content on an image or video"
    )
    overlay.add_argument("input", type=Path, help="input image or video")
    overlay.add_argument("--calibration", type=Path, required=True)
    overlay.add_argument("--output", type=Path, default=None)
    overlay.add_argument("--marker-length", type=float, default=0.15, help="marker side in metres")
    overlay.add_argument("--dictionary", default="DICT_4X4_50")
    overlay.add_argument(
        "--content", type=Path, default=None, help="JSON file mapping marker ids to exhibit text"
    )
    overlay.add_argument("--no-axes", action="store_true", help="do not draw marker axes")
    overlay.set_defaults(handler=_handle_overlay)

    return parser


def _load_calibration(path: Path) -> CameraIntrinsics:
    return CameraIntrinsics.load(path)


def _handle_calibrate(args: argparse.Namespace) -> int:
    views = list_view_files(args.views)
    intrinsics = calibrate_from_files(
        views, args.cols, args.rows, args.square_size, args.min_views
    )
    output = intrinsics.save(args.output)
    print(f"calibrated from {intrinsics.num_views} of {len(views)} views")
    print(f"focal length: {intrinsics.focal_length_px:.1f} px")
    print(f"principal point: ({intrinsics.camera_matrix[0, 2]:.1f}, {intrinsics.camera_matrix[1, 2]:.1f}) px")
    print(f"RMS reprojection error: {intrinsics.rms_reprojection_error:.3f} px")
    print(f"saved {output}")
    return 0


def _detect_directory(args: argparse.Namespace) -> int:
    """Detect markers in every image of a directory.

    This is the route for a directory of your own captures: the published
    photographs in ``data/real_images`` carry the dictionary they were taken
    with in a table, and every other file uses ``--dictionary``.
    """
    rows = []
    for path in list_images(args.image, recursive=args.recursive):
        dictionary = KNOWN_DICTIONARIES.get(path.name, args.dictionary)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            rows.append({"image": path.name, "dictionary": dictionary, "error": "could not read image"})
            continue
        detections = MarkerDetector(dictionary).detect(image)
        rows.append(
            {
                "image": path.name,
                "dictionary": dictionary,
                "markers": len(detections),
                "ids": [detection.marker_id for detection in detections],
            }
        )

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    found = sum(row.get("markers", 0) for row in rows)
    with_markers = sum(1 for row in rows if row.get("markers", 0) > 0)
    print(f"{len(rows)} images, {with_markers} with at least one marker, {found} markers detected")
    for row in rows:
        if "error" in row:
            print(f"  {row['image']:30s} {row['error']}")
            continue
        print(f"  {row['image']:30s} {row['dictionary']:18s} {row['markers']:3d} markers")
    return 0


def _handle_detect(args: argparse.Namespace) -> int:
    if args.image.is_dir():
        return _detect_directory(args)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {args.image}")
    detector = MarkerDetector(args.dictionary)
    detections = detector.detect(image)
    if args.json:
        payload = [
            {
                "marker_id": detection.marker_id,
                "corners": np.asarray(detection.corners, dtype=float).tolist(),
                "side_length_px": round(detection.side_length_px(), 2),
            }
            for detection in detections
        ]
        print(json.dumps(payload, indent=2))
        return 0
    print(f"{len(detections)} marker(s) detected")
    for detection in detections:
        centre = detection.centroid()
        print(
            f"  id {detection.marker_id:3d}  centre ({centre[0]:7.1f}, {centre[1]:7.1f})  "
            f"side {detection.side_length_px():6.1f} px"
        )
    return 0


def _handle_pose(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {args.image}")
    intrinsics = _load_calibration(args.calibration)
    detections = MarkerDetector(args.dictionary).detect(image)
    rows = []
    for detection in detections:
        try:
            pose = estimate_marker_pose(
                detection.corners, intrinsics, args.marker_length, detection.marker_id
            )
        except PoseEstimationError as error:
            rows.append({"marker_id": detection.marker_id, "error": str(error)})
            continue
        rows.append(pose.as_dict())
    print(json.dumps(rows, indent=2))
    return 0


def _process_frame(
    frame: np.ndarray,
    detector: MarkerDetector,
    intrinsics: CameraIntrinsics,
    content: dict[int, ExhibitContent],
    marker_length: float,
    draw_axes: bool,
) -> np.ndarray:
    detections = detector.detect(frame)
    poses = estimate_poses(detections, intrinsics, marker_length)
    return render_overlay(frame, poses, content, intrinsics, marker_length, draw_axes=draw_axes)


def _handle_overlay(args: argparse.Namespace) -> int:
    if not args.input.is_file():
        raise FileNotFoundError(f"input not found: {args.input}")
    intrinsics = _load_calibration(args.calibration)
    content = load_content(args.content) if args.content else DEFAULT_CONTENT
    detector = MarkerDetector(args.dictionary)
    draw_axes = not args.no_axes

    if args.input.suffix.lower() in VIDEO_SUFFIXES:
        output = args.output or Path("data/output") / f"{args.input.stem}_overlay.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(args.input))
        if not capture.isOpened():
            raise ValueError(f"could not open video: {args.input}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        writer = None
        frames = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                rendered = _process_frame(
                    frame, detector, intrinsics, content, args.marker_length, draw_axes
                )
                if writer is None:
                    height, width = rendered.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                    )
                writer.write(rendered)
                frames += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if frames == 0:
            raise ValueError(f"no frames could be read from {args.input}")
        print(f"wrote {frames} frames to {output}")
        return 0

    frame = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"could not read image: {args.input}")
    rendered = _process_frame(frame, detector, intrinsics, content, args.marker_length, draw_axes)
    output = args.output or Path("data/output") / f"{args.input.stem}_overlay.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), rendered):
        raise ValueError(f"could not write output image: {output}")
    print(f"wrote {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (FileNotFoundError, ValueError, PoseEstimationError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

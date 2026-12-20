"""Command-line entry point for the ring-road lane and vehicle-edge detector.

The lane half keeps the classical pipeline of the original baseline: grayscale,
Gaussian blur, Canny, a trapezoidal ROI, a probabilistic Hough transform,
slope-based left/right grouping and a least-squares line fit. The vehicle half
adds oriented Sobel edge maps, side-edge pairing on the road plane and box
scoring (``vehicle_edges``).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lane_fitting import draw_lanes, find_segments, fit_lane_lines
from preprocessing import preprocess, to_grayscale, validate_frame
from vehicle_edges import Box, SideEdge, detect_vehicle_edges, draw_vehicles

DEFAULT_OUTPUT = "data/output/lanes.mp4"
DEFAULT_FPS = 25.0

Line = tuple[int, int, int, int]


@dataclass
class VehicleDetection:
    """Result of running the vehicle-edge stage on a single frame."""

    overlay: np.ndarray
    boxes: list[Box]
    scores: list[float]
    side_edges: list[SideEdge]

    @property
    def detected(self) -> bool:
        """True when at least one vehicle candidate passed the score threshold."""
        return bool(self.boxes)


@dataclass
class LaneDetection:
    """Result of running the detector on a single frame."""

    overlay: np.ndarray
    left_line: Line | None
    right_line: Line | None
    roi_edges: np.ndarray
    segments: np.ndarray

    @property
    def detected(self) -> bool:
        """True when both lane boundaries were found."""
        return self.left_line is not None and self.right_line is not None


def detect_lanes(frame: np.ndarray) -> LaneDetection:
    """Detect lane markings in one BGR frame.

    Raises ``ValueError`` for an empty frame or one that is not a ``uint8``
    image with 2 or 3 dimensions.
    """
    frame = validate_frame(frame)
    _, _, roi_edges = preprocess(frame)
    segments = find_segments(roi_edges)
    left_line, right_line = fit_lane_lines(segments, frame.shape[0])
    overlay = draw_lanes(frame, (left_line, right_line))
    return LaneDetection(overlay, left_line, right_line, roi_edges, segments)


def detect_vehicles(frame: np.ndarray) -> VehicleDetection:
    """Detect vehicle candidates in one BGR frame.

    Raises ``ValueError`` for an empty frame or one that is not a ``uint8``
    image with 2 or 3 dimensions, exactly like :func:`detect_lanes`.
    """
    frame = validate_frame(frame)
    edges = detect_vehicle_edges(to_grayscale(frame))
    overlay = draw_vehicles(frame, edges.boxes, edges.scores)
    return VehicleDetection(overlay, edges.boxes, edges.scores, edges.side_edges)


def process_video(
    video_path: str,
    output_path: str,
    max_frames: int | None = None,
    lanes_only: bool = False,
) -> int:
    """Annotate every frame of a video and write it to ``output_path``.

    Returns the number of frames written. Raises ``FileNotFoundError`` when the
    input cannot be opened as a video.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise FileNotFoundError(f"cannot open video: {video_path}")

    writer = None
    frames = 0
    try:
        while max_frames is None or frames < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            detection = detect_lanes(frame)
            overlay = detection.overlay
            if not lanes_only:
                vehicles = detect_vehicles(frame)
                overlay = draw_vehicles(overlay, vehicles.boxes, vehicles.scores)
            if writer is None:
                fps = capture.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
                height, width = overlay.shape[:2]
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
            writer.write(overlay)
            frames += 1
    finally:
        if writer is not None:
            writer.release()
        capture.release()
    return frames


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detect lane markings and vehicle candidates in a road video and write "
            "an annotated copy."
        )
    )
    parser.add_argument("video", help="path to the input video")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"path of the annotated output video (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="stop after this many frames (useful for a quick check)",
    )
    parser.add_argument(
        "--lanes-only",
        action="store_true",
        help="draw lane boundaries only, as the earlier lane-marking detector did",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        frames = process_video(args.video, args.output, args.max_frames, args.lanes_only)
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if frames == 0:
        print(f"error: no frames could be read from {args.video}", file=sys.stderr)
        return 1
    print(f"Processed {frames} frames -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

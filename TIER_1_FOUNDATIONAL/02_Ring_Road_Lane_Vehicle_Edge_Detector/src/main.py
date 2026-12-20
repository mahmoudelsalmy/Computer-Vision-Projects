"""Classical lane-marking and road-scene edge detection for dashcam video."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def _validate_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a NumPy array")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must be a non-empty BGR image with 3 channels")
    if frame.dtype != np.uint8:
        raise ValueError("frame must use uint8 pixel values")


def region_mask(shape: tuple[int, ...]) -> np.ndarray:
    """Return a trapezoidal road-region mask for an image shape."""
    height, width = shape[:2]
    if height < 2 or width < 2:
        raise ValueError("image dimensions must be at least 2x2")
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.array(
        [[
            (int(0.08 * width), height - 1),
            (int(0.42 * width), int(0.60 * height)),
            (int(0.58 * width), int(0.60 * height)),
            (int(0.95 * width), height - 1),
        ]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, polygon, 255)
    return mask


def _fit_lane_line(
    segments: Iterable[tuple[int, int, int, int]],
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    points: list[tuple[int, int]] = []
    for x1, y1, x2, y2 in segments:
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.35 or abs(slope) > 3.0:
            continue
        points.extend(((x1, y1), (x2, y2)))

    if len(points) < 2:
        return None

    data = np.asarray(points, dtype=np.float32)
    vx, vy, x0, y0 = cv2.fitLine(
        data, cv2.DIST_L2, 0, 0.01, 0.01
    ).flatten()
    if abs(float(vy)) < 1e-6:
        return None

    y_bottom = height - 1
    y_top = int(0.60 * height)
    x_bottom = int(x0 + (y_bottom - y0) * vx / vy)
    x_top = int(x0 + (y_top - y0) * vx / vy)
    return (x_bottom, y_bottom), (x_top, y_top)


def detect_lanes(
    frame: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a lane-overlay frame and Canny edges restricted to the road ROI."""
    _validate_frame(frame)
    if not (0 <= canny_low < canny_high <= 255):
        raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255")

    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    road_edges = cv2.bitwise_and(edges, region_mask(frame.shape))

    segments = cv2.HoughLinesP(
        road_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=45,
        minLineLength=max(20, int(width * 0.04)),
        maxLineGap=max(20, int(width * 0.08)),
    )

    left_segments: list[tuple[int, int, int, int]] = []
    right_segments: list[tuple[int, int, int, int]] = []
    if segments is not None:
        for x1, y1, x2, y2 in segments[:, 0]:
            if x1 == x2:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if slope < -0.35:
                left_segments.append((x1, y1, x2, y2))
            elif slope > 0.35:
                right_segments.append((x1, y1, x2, y2))

    overlay = frame.copy()
    for group in (left_segments, right_segments):
        line = _fit_lane_line(group, height)
        if line is not None:
            cv2.line(overlay, line[0], line[1], (0, 220, 0), 5)

    return overlay, road_edges


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    edges_path: str | Path | None = None,
) -> int:
    """Process a video and return the number of frames written."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"Could not open input video: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    edge_writer = None
    writer = None
    frame_count = 0
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            overlay, road_edges = detect_lanes(frame)
            height, width = overlay.shape[:2]

            if writer is None:
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise OSError(f"Could not create output video: {output_path}")

            writer.write(overlay)
            if edges_path is not None:
                if edge_writer is None:
                    edge_path = Path(edges_path)
                    edge_path.parent.mkdir(parents=True, exist_ok=True)
                    edge_writer = cv2.VideoWriter(
                        str(edge_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height),
                        isColor=False,
                    )
                    if not edge_writer.isOpened():
                        raise OSError(f"Could not create edge video: {edge_path}")
                edge_writer.write(road_edges)
            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if edge_writer is not None:
            edge_writer.release()

    if frame_count == 0:
        raise ValueError(f"No readable frames found in input video: {input_path}")
    return frame_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect lane markings and road-scene edges in dashcam footage."
    )
    parser.add_argument("video", help="Path to an input video")
    parser.add_argument(
        "--output", default="data/output/lanes.mp4",
        help="Path for the annotated output video",
    )
    parser.add_argument(
        "--edges-output", default=None,
        help="Optional path for the road-region edge video",
    )
    args = parser.parse_args()
    count = process_video(args.video, args.output, args.edges_output)
    print(f"Processed {count} frames. Annotated video: {args.output}")


if __name__ == "__main__":
    main()

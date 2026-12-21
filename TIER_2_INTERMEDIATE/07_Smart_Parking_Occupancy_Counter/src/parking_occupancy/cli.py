"""Command line interface for the parking occupancy counter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

from .annotate import draw_overlay
from .classify import ThresholdClassifier
from .features import FEATURE_NAMES
from .pipeline import FrameResult, OccupancyPipeline
from .rois import RoiError, load_rois
from .scoring import LinearScoreModel, load_detector, save_detector
from .smoothing import HysteresisVoteSmoother
from .timeline import TimelineRecorder

DEFAULT_MODEL = Path("models/score_model.json")
DEFAULT_FPS_IMAGE_SEQUENCE = 2.0


class InputError(RuntimeError):
    """Raised when an input source cannot be read."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parking-occupancy",
        description="Count occupied parking bays in fixed-camera footage.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="video file to process")
    source.add_argument("--frames-dir", type=Path,
                        help="directory of image frames, processed in filename order")
    parser.add_argument("--pattern", default="*.jpg",
                        help="glob used with --frames-dir (default: *.jpg)")
    parser.add_argument("--rois", type=Path, required=True, help="JSON file with bay polygons")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help=f"detector JSON with score weights and threshold (default: {DEFAULT_MODEL})")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="JSON with labelled feature rows: {'rows': [[...]], 'labels': [...]}")
    parser.add_argument("--save-model", type=Path, default=None,
                        help="write the fitted detector to this path (with --calibration)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the detector's decision threshold")
    parser.add_argument("--polarity", choices=[">", "<"], default=None,
                        help="override which side of the threshold means occupied")
    parser.add_argument("--out-video", type=Path, help="annotated output video (mp4)")
    parser.add_argument("--out-timeline", type=Path,
                        help="per-bay timeline; .csv or .json selects the format")
    parser.add_argument("--fps", type=float, default=None,
                        help="output video frame rate (default: source rate, 2.0 for image folders)")
    parser.add_argument("--window", type=int, default=5,
                        help="temporal smoothing window in frames (default: 5)")
    parser.add_argument("--min-votes", type=int, default=3,
                        help="votes needed inside the window to change a bay (default: 3)")
    parser.add_argument("--hysteresis", type=float, default=0.1,
                        help="dead band in score standard deviations (default: 0.1)")
    parser.add_argument("--strong-margin", type=float, default=0.5,
                        help="margin at which a change is accepted without a vote (default: 0.5)")
    parser.add_argument("--canny-low", type=int, default=60, help="Canny low threshold (default: 60)")
    parser.add_argument("--canny-high", type=int, default=140, help="Canny high threshold (default: 140)")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames")
    parser.add_argument("--quiet", action="store_true", help="suppress per-frame progress")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        rois = load_rois(args.rois)
    except RoiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    detector = _resolve_detector(args)
    if detector is None:
        return 2
    model, classifier, provenance = detector

    smoother = HysteresisVoteSmoother(
        classifier, window=args.window, min_votes=args.min_votes,
        hysteresis=args.hysteresis, strong_margin=args.strong_margin,
    )
    pipeline = OccupancyPipeline(rois, model, classifier, smoother,
                                 canny_low=args.canny_low, canny_high=args.canny_high)

    try:
        if args.video is not None:
            frames = _iter_video(args.video, args.max_frames)
            source_fps = _video_fps(args.video)
        else:
            frames = _iter_image_dir(args.frames_dir, args.pattern, args.max_frames)
            source_fps = DEFAULT_FPS_IMAGE_SEQUENCE
        fps = args.fps or source_fps or DEFAULT_FPS_IMAGE_SEQUENCE
        writer = _VideoWriter(args.out_video, fps) if args.out_video else None
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    recorder = TimelineRecorder()
    last: FrameResult | None = None
    try:
        for index, (frame, timestamp_s) in enumerate(frames):
            result = pipeline.process(frame, timestamp_s=timestamp_s, frame_index=index)
            recorder.add(result)
            last = result
            if writer is not None:
                writer.write(draw_overlay(frame, result, rois))
            if not args.quiet:
                print(
                    f"frame {index:5d}  occupied {result.occupied_count:3d}/{len(result.observations)}"
                    f"  rate {result.occupancy_rate * 100:5.1f}%",
                    flush=True,
                )
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if writer is not None:
            writer.close()

    if last is None:
        print("error: no frames were read from the input", file=sys.stderr)
        return 2

    summary = recorder.summary()
    if args.out_timeline is not None:
        if args.out_timeline.suffix.lower() == ".json":
            recorder.write_json(args.out_timeline)
        else:
            recorder.write_csv(args.out_timeline)
        print(f"timeline written to {args.out_timeline}")
    if args.out_video is not None:
        print(f"annotated video written to {args.out_video}")

    print(
        f"processed {summary['frames']} frames over {summary['bays']} bays; "
        f"mean occupancy {summary['mean_occupancy_rate'] * 100:.1f}% "
        f"(min {summary['min_occupancy_rate'] * 100:.1f}%, "
        f"max {summary['max_occupancy_rate'] * 100:.1f}%)"
    )
    print(f"detector: threshold={classifier.threshold:.4f} polarity={classifier.polarity}"
          f" scale={classifier.scale:.4f}")
    if provenance.get("calibration_sequence"):
        print(f"calibration: {provenance['calibration_sequence']}"
              f" ({provenance.get('samples', '?')} labelled bay-frames)")
    return 0


def _resolve_detector(args: argparse.Namespace):
    if args.calibration is not None:
        try:
            payload = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
            rows = payload["rows"]
            labels = payload["labels"]
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            print(f"error: cannot read calibration file {args.calibration}: {exc}", file=sys.stderr)
            return None
        try:
            model = LinearScoreModel.fit(rows, labels, FEATURE_NAMES)
            scores = [model.score(_RowFeatures(values)) for values in rows]
            classifier = ThresholdClassifier.calibrate(scores, labels)
        except ValueError as exc:
            print(f"error: calibration failed: {exc}", file=sys.stderr)
            return None
        provenance = {"calibration_sequence": str(args.calibration),
                      "samples": len(labels),
                      "positive_rate": round(sum(labels) / len(labels), 4)}
        if args.save_model is not None:
            save_detector(args.save_model, model, classifier, provenance)
            print(f"detector written to {args.save_model}")
        return model, classifier, provenance

    try:
        model, classifier, provenance = load_detector(args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    if args.threshold is not None or args.polarity is not None:
        classifier = ThresholdClassifier(
            threshold=args.threshold if args.threshold is not None else classifier.threshold,
            polarity=args.polarity or classifier.polarity,
            scale=classifier.scale,
        )
    return model, classifier, provenance


class _RowFeatures:
    """Adapts a raw feature row to the attribute interface the model scores."""

    def __init__(self, values: Sequence[float], names: Sequence[str] = FEATURE_NAMES) -> None:
        if len(values) != len(names):
            raise ValueError(f"expected {len(names)} features, got {len(values)}")
        for name, value in zip(names, values):
            setattr(self, name, float(value))

    def as_vector(self, names: Sequence[str] = FEATURE_NAMES) -> list[float]:
        return [float(getattr(self, name)) for name in names]


def _iter_video(path: Path, max_frames: int | None) -> Iterator[tuple[np.ndarray, float | None]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise InputError(f"cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    index = 0
    try:
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame, (index / fps) if fps else float(index)
            index += 1
    finally:
        capture.release()
    if index == 0:
        raise InputError(f"video contains no readable frames: {path}")


def _video_fps(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise InputError(f"cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    capture.release()
    return float(fps)


def _iter_image_dir(directory: Path, pattern: str,
                    max_frames: int | None) -> Iterator[tuple[np.ndarray, float | None]]:
    if not directory.is_dir():
        raise InputError(f"frames directory not found: {directory}")
    files = sorted(directory.glob(pattern))
    if not files:
        raise InputError(f"no files matching {pattern!r} in {directory}")
    for index, file_path in enumerate(files):
        if max_frames is not None and index >= max_frames:
            break
        frame = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise InputError(f"cannot read image: {file_path}")
        yield frame, float(index)


class _VideoWriter:
    def __init__(self, path: Path, fps: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._writer: cv2.VideoWriter | None = None
        self._fps = fps

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(self.path), fourcc, self._fps, (width, height))
            if not self._writer.isOpened():
                raise InputError(f"cannot open video writer for {self.path}")
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

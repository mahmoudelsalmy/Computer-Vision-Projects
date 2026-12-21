"""Command line entry point for the vehicle counter and classifier.

Examples
--------
Count vehicles in one clip and write an annotated video::

    python src/main.py data/input/clip.avi -o data/output/annotated.mp4

Write a JSON summary and three annotated stills::

    python src/main.py data/input/clip.avi --json data/output/clip.json \
        --stills 10,25,40 --stills-dir data/output/stills

Run without the classifier (counting only)::

    python src/main.py data/input/clip.avi --no-classify
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vehicle_counter.classifier import CLASSES, VehicleClassifier  # noqa: E402
from vehicle_counter.detector import DetectorConfig  # noqa: E402
from vehicle_counter.pipeline import PipelineConfig, VideoProcessor, write_summary  # noqa: E402
from vehicle_counter.tracker import TrackerConfig  # noqa: E402

DEFAULT_MODEL = PROJECT_ROOT / "models" / "vehicle_classifier.npz"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vehicle-counter",
        description="Detect, track, count and classify vehicles crossing a virtual line.",
    )
    parser.add_argument("video", help="input video file")
    parser.add_argument("-o", "--output", default=None, help="annotated output video path")
    parser.add_argument("--no-video", action="store_true", help="do not write an annotated video")
    parser.add_argument("--json", dest="json_path", default=None, help="write a JSON summary here")
    parser.add_argument("--line", type=float, default=0.70,
                        help="counting line as a fraction of frame height (default 0.70)")
    parser.add_argument("--line-px", type=int, default=None,
                        help="counting line in pixels (overrides --line)")
    parser.add_argument("--direction", choices=("down", "up", "both"), default="down",
                        help="counting direction (default down)")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="drop this many frames at the start (default 0)")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N processed frames")
    parser.add_argument("--min-area", type=int, default=None, help="minimum contour area in pixels")
    parser.add_argument("--stitch-window", type=int, default=0,
                        help="stitch a fragment reappearing above the line to a track "
                             "retired within N frames (0 disables, default 0)")
    parser.add_argument("--stitch-distance", type=float, default=25.0,
                        help="maximum horizontal distance in pixels for a stitch (default 25)")
    parser.add_argument("--extrapolate-frames", type=int, default=12,
                        help="project a crossing forward for tracks that stop short of the "
                             "line, up to N frames (0 disables, default 12)")
    parser.add_argument("--max-area", type=int, default=None, help="maximum contour area in pixels")
    parser.add_argument("--var-threshold", type=float, default=None,
                        help="MOG2 variance threshold")
    parser.add_argument("--history", type=int, default=None, help="MOG2 history length")
    parser.add_argument("--min-hits", type=int, default=None,
                        help="detections needed before a track counts as a vehicle")
    parser.add_argument("--max-missed", type=int, default=None,
                        help="frames a track survives without a detection")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="classifier model file")
    parser.add_argument("--no-classify", action="store_true", help="skip the classification stage")
    parser.add_argument("--stills", default="", help="comma separated frame indices to save as PNG")
    parser.add_argument("--stills-dir", default=None, help="directory for saved stills")
    parser.add_argument("--crossing-stills", type=int, default=0,
                        help="save the annotated frame of the first N crossings")
    parser.add_argument("--quiet", action="store_true", help="only print the final total")
    return parser


def parse_still_frames(value: str) -> List[int]:
    frames: List[int] = []
    for chunk in value.replace(" ", "").split(","):
        if not chunk:
            continue
        try:
            frames.append(int(chunk))
        except ValueError as exc:
            raise SystemExit(f"invalid frame index in --stills: {chunk!r}") from exc
    return frames


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"error: input video not found: {video_path}", file=sys.stderr)
        return 1

    output_path = None
    if not args.no_video:
        output_path = args.output or str(
            PROJECT_ROOT / "data" / "output" / f"{video_path.stem}_annotated.mp4"
        )

    detector_kwargs = {}
    if args.min_area is not None:
        detector_kwargs["min_area"] = args.min_area
    if args.max_area is not None:
        detector_kwargs["max_area"] = args.max_area
    if args.var_threshold is not None:
        detector_kwargs["var_threshold"] = args.var_threshold
    if args.history is not None:
        detector_kwargs["history"] = args.history
    detector_config = DetectorConfig(**detector_kwargs)

    tracker_kwargs = {}
    if args.min_hits is not None:
        tracker_kwargs["min_hits"] = args.min_hits
    if args.max_missed is not None:
        tracker_kwargs["max_missed"] = args.max_missed
    tracker_config = TrackerConfig(**tracker_kwargs)

    config = PipelineConfig(
        detector=detector_config,
        tracker=tracker_config,
        line_fraction=args.line,
        line_y=float(args.line_px) if args.line_px is not None else None,
        direction=args.direction,
        skip_frames=args.skip_frames,
        max_frames=args.max_frames,
        stitch_window=args.stitch_window,
        stitch_distance=args.stitch_distance,
        extrapolate_frames=args.extrapolate_frames,
    )

    classifier = None
    if not args.no_classify:
        model_path = Path(args.model)
        if model_path.exists():
            classifier = VehicleClassifier.load(str(model_path))
        else:
            print(
                f"warning: classifier model not found at {model_path}; "
                "running counting only, every counted vehicle is unclassified",
                file=sys.stderr,
            )

    processor = VideoProcessor(config=config, classifier=classifier)
    try:
        summary = processor.process(
            str(video_path),
            output_path=output_path,
            stills_dir=args.stills_dir,
            still_frames=parse_still_frames(args.stills),
            crossing_stills=args.crossing_stills,
        )
    except (FileNotFoundError, IOError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json_path:
        write_summary(summary, args.json_path)

    if args.quiet:
        print(summary["total_crossings"])
    else:
        print(f"video            : {summary['video']}")
        print(f"resolution       : {summary['width']}x{summary['height']} @ {summary['fps']} fps")
        print(f"frames processed : {summary['frames_processed']}")
        print(f"counting line    : y={summary['line_y']:.1f} ({args.direction})")
        print(f"total crossings  : {summary['total_crossings']}")
        for name in CLASSES:
            print(f"  {name:<12}: {summary['by_class'].get(name, 0)}")
        if summary["unclassified"]:
            print(f"  unclassified: {summary['unclassified']}")
        if summary["output_video"]:
            print(f"annotated video  : {summary['output_video']}")
        print(f"processing speed : {summary['fps_processed']} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

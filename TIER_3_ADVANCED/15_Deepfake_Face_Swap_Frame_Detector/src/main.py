"""Command line entry point for the face-swap frame detector.

Examples
--------
Extract face crops from a video::

    python -m src.main crops path/to/video.mp4 --output data/face_crops

Score a video with a trained checkpoint::

    python -m src.main predict path/to/video.mp4 --checkpoint models/face_classifier.pt
"""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

import torch

from . import face_detect, model as model_lib, predict


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    crops = subparsers.add_parser("crops", help="Write resized face crops from a video")
    crops.add_argument("video")
    crops.add_argument("--output", default="data/face_crops")
    crops.add_argument("--size", type=int, default=224)
    crops.add_argument("--stride", type=int, default=5)

    score = subparsers.add_parser("predict", help="Score a video as real or manipulated")
    score.add_argument("video")
    score.add_argument("--checkpoint", default="models/face_classifier.pt")
    score.add_argument("--threshold", type=float, default=0.5)
    score.add_argument("--stride", type=int, default=1)
    score.add_argument("--method", default="mean", choices=["mean", "majority"])

    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    if args.command == "crops":
        counts = face_detect.extract_faces_from_video(
            args.video, args.output, size=args.size, stride=args.stride
        )
        print(json.dumps(counts))
        return 0

    net, config, _ = model_lib.load_checkpoint(args.checkpoint)
    result = predict.predict_video(
        args.video,
        net,
        face_detect.HaarFaceDetector(),
        input_size=int(config.get("input_size", 64)),
        threshold=args.threshold,
        stride=args.stride,
        method=args.method,
    )
    payload = {k: v for k, v in result.items() if k != "frame_scores"}
    payload["frame_scores"] = [round(float(s), 4) for s in result.get("frame_scores", [])]
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

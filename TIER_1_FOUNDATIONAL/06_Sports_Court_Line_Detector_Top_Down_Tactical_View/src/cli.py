"""Command line interface for the court line detector."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import court
import detect
import geometry
import render


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect a tennis court and render a top-down tactical view.")
    parser.add_argument("image", help="input frame")
    parser.add_argument("-o", "--output", default="data/output/topdown.png",
                        help="where to write the top-down view")
    parser.add_argument("--corners", default=None,
                        help='manual corners in court order, "x,y;x,y;x,y;x,y": '
                             "two on one baseline, then the other baseline")
    parser.add_argument("--px-per-metre", type=float,
                        default=court.DEFAULT_PIXELS_PER_METRE,
                        help="scale of the top-down canvas")
    parser.add_argument("--debug-dir", default=None,
                        help="write the detected-line overlay here as well")
    parser.add_argument("--line-selection", choices=("support", "balanced"), default="support",
                        help="candidate line budget strategy; balanced is experimental")
    parser.add_argument("--json", action="store_true", help="print a JSON result")
    return parser.parse_args(argv)


def parse_corners(text: str) -> np.ndarray:
    """Parse ``"x,y;x,y;x,y;x,y"`` into a 4x2 array."""
    points = []
    for chunk in text.replace("|", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError(f"cannot read a point from {chunk!r}")
        points.append([float(parts[0]), float(parts[1])])
    if len(points) != 4:
        raise ValueError("expected four corners")
    return np.asarray(points, dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        print(f"error: cannot read image {args.image!r}", file=sys.stderr)
        return 2

    try:
        if args.corners:
            detection = detect.detection_from_corners(
                parse_corners(args.corners), image.shape[:2], args.px_per_metre)
        else:
            detection = detect.detect_court(
                image, pixels_per_metre=args.px_per_metre,
                line_selection=args.line_selection,
            )
    except (ValueError, geometry.CourtGeometryError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if detection is None:
        print("error: no court detected; pass --corners with the four court corners",
              file=sys.stderr)
        return 1

    topdown = render.render_topdown(image, detection.homography, args.px_per_metre)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), topdown)

    if args.debug_dir:
        debug_dir = Path(args.debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        overlay = render.draw_detection(image, detection)
        cv2.imwrite(str(debug_dir / "detection.png"), overlay)
        cv2.imwrite(str(debug_dir / "topdown_model.png"),
                    render.draw_court_overlay(topdown, args.px_per_metre))

    metres = geometry.image_to_court_points(detection.homography,
                                            detection.canvas_order, args.px_per_metre)
    result = {
        "method": detection.method,
        "score": None if detection.score is None else round(float(detection.score), 4),
        "template_score": None if detection.template_score != detection.template_score
        else round(float(detection.template_score), 4),
        "edge_score": None if detection.edge_score != detection.edge_score
        else round(float(detection.edge_score), 4),
        "corners_px": detection.canvas_order.round(2).tolist(),
        "corners_m": metres.round(3).tolist(),
        "canvas_px": list(topdown.shape[1::-1]),
        "aspect_ratio": round(topdown.shape[1] / topdown.shape[0], 4),
        "court_aspect_ratio": round(court.ASPECT_RATIO, 4),
        "output": str(output_path),
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"method {result['method']}  score {result['score']}")
        print(f"corners (px) {result['corners_px']}")
        print(f"top-down {result['canvas_px'][0]}x{result['canvas_px'][1]} -> {output_path}")
    return 0

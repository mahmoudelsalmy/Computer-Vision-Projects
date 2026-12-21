"""Command line interface for the Egyptian coin counter."""

from __future__ import annotations

import argparse
import json
import sys

import cv2
from pathlib import Path
from typing import List, Optional

from .calibration import mm_per_pixel_from_reference
from .config import ConfigError, load_denominations
from .counter import annotate, count_coins
from .detection import DEFAULT_PARAMS, DetectionParams, ImageReadError, read_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "data" / "coin_sizes.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "output" / "coins.jpg"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coin-counter",
        description="Count Egyptian coins in an overhead photo and total their value.",
    )
    parser.add_argument("image", help="path to the input image")
    parser.add_argument(
        "--mm-per-pixel",
        type=float,
        default=None,
        help="scale factor from pixels to millimetres",
    )
    parser.add_argument(
        "--reference-px",
        type=float,
        default=None,
        help="pixel diameter of a reference object of known size",
    )
    parser.add_argument(
        "--reference-mm",
        type=float,
        default=None,
        help="real diameter in millimetres of that reference object",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="denomination configuration (default: data/coin_sizes.json)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="annotated image to write (default: data/output/coins.jpg)",
    )
    parser.add_argument(
        "--param2",
        type=float,
        default=DEFAULT_PARAMS.param2,
        help="Hough accumulator threshold; lower detects more circles",
    )
    parser.add_argument(
        "--param1",
        type=float,
        default=DEFAULT_PARAMS.param1,
        help="Canny high threshold inside the Hough transform",
    )
    parser.add_argument(
        "--dp",
        type=float,
        default=DEFAULT_PARAMS.dp,
        help="inverse accumulator resolution",
    )
    parser.add_argument(
        "--min-dist",
        type=float,
        default=DEFAULT_PARAMS.min_dist,
        help="minimum distance between circle centres in pixels; set it near the smallest coin diameter",
    )
    parser.add_argument(
        "--blur",
        type=int,
        default=DEFAULT_PARAMS.blur_ksize,
        help="median blur kernel size (odd)",
    )
    parser.add_argument(
        "--min-radius",
        type=int,
        default=DEFAULT_PARAMS.min_radius,
        help="minimum circle radius in pixels",
    )
    parser.add_argument(
        "--max-radius",
        type=int,
        default=DEFAULT_PARAMS.max_radius,
        help="maximum circle radius in pixels",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the full per-coin result as JSON",
    )
    return parser


def _resolve_scale(args: argparse.Namespace) -> float:
    given = args.mm_per_pixel is not None
    has_reference = args.reference_px is not None or args.reference_mm is not None
    if given and has_reference:
        raise ValueError("use either --mm-per-pixel or a --reference-px/--reference-mm pair, not both")
    if given:
        if args.mm_per_pixel <= 0:
            raise ValueError("--mm-per-pixel must be positive")
        return float(args.mm_per_pixel)
    if has_reference:
        if args.reference_px is None or args.reference_mm is None:
            raise ValueError("a reference calibration needs both --reference-px and --reference-mm")
        return mm_per_pixel_from_reference(args.reference_px, args.reference_mm)
    raise ValueError("a scale is required: pass --mm-per-pixel or a reference object")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        scale = _resolve_scale(args)
        denominations = load_denominations(args.config)
        image = read_image(args.image)
        params = DetectionParams(
            blur_ksize=args.blur,
            dp=args.dp,
            min_dist=args.min_dist,
            param1=args.param1,
            param2=args.param2,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
        )
        result = count_coins(image, scale, denominations, params)
    except (ConfigError, ImageReadError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output_path = Path(args.output) if args.output else DEFAULT_OUTPUT
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not _write_image(output_path, annotate(image, result)):
        print(f"error: could not write annotated image to {output_path}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(f"detected {result.detected} circles, accepted {result.accepted}")
        for coin in result.coins:
            if coin.assignment.accepted:
                print(
                    f"  ({coin.circle.x}, {coin.circle.y}) r={coin.circle.radius}px "
                    f"{coin.diameter_mm:.1f} mm -> {coin.assignment.label}"
                )
            else:
                print(
                    f"  ({coin.circle.x}, {coin.circle.y}) r={coin.circle.radius}px "
                    f"{coin.diameter_mm:.1f} mm -> unassigned"
                )
        print(f"total: {result.total_value:.2f} EGP")
        print(f"annotated image: {output_path}")
    return 0


def _write_image(path: Path, image) -> bool:
    try:
        return bool(cv2.imwrite(str(path), image))
    except cv2.error:
        return False


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Command line interface for the tag rectifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import cv2

from .detection import detection_overlay
from .errors import TagRectError
from .illumination import WB_METHODS
from .ocr import is_available as ocr_is_available
from .ocr import unavailable_reason
from .pipeline import RectifyOptions, parse_corner_string, process_file
from .geometry import ID_CARD_ASPECT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tag-rectifier",
        description=(
            "Detect an ID card or luggage tag, rectify it to a canonical aspect "
            "ratio, correct uneven lighting, and optionally read its text."
        ),
    )
    parser.add_argument("image", help="path to the input photograph")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="path for the enhanced image (default: data/output/<name>_enhanced.jpg)",
    )
    parser.add_argument(
        "--rectified-output",
        default=None,
        help="also write the geometry-corrected image before enhancement",
    )
    parser.add_argument(
        "--corners",
        default=None,
        help="manual corners as 'x1,y1;x2,y2;x3,y3;x4,y4', skipping detection",
    )
    parser.add_argument(
        "--aspect",
        default=None,
        help=(
            "canonical width/height ratio of the tag, or 'auto' to estimate it "
            f"from the quadrilateral (default: {ID_CARD_ASPECT:.3f}, ISO ID-1)"
        ),
    )
    parser.add_argument(
        "--white-balance",
        choices=list(WB_METHODS),
        default="shades_of_gray",
        help="colour cast estimator (default: shades_of_gray)",
    )
    parser.add_argument(
        "--no-flatten",
        action="store_true",
        help="disable illumination-field flattening",
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="disable local contrast enhancement",
    )
    parser.add_argument(
        "--clahe-clip", type=float, default=2.0, help="CLAHE clip limit (default: 2.0)"
    )
    parser.add_argument(
        "--clahe-tiles", type=int, default=8, help="CLAHE tile grid size (default: 8)"
    )
    parser.add_argument("--ocr", action="store_true", help="also extract text")
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="write a detection overlay and the rectified image to this directory",
    )
    parser.add_argument(
        "--json", action="store_true", help="print a JSON summary instead of plain text"
    )
    return parser


def _default_output(input_path: Path) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "data" / "output" / f"{input_path.stem}_enhanced.jpg"


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    input_path = Path(args.image)

    if args.aspect is None:
        aspect, auto_aspect = ID_CARD_ASPECT, False
    elif args.aspect.strip().lower() == "auto":
        aspect, auto_aspect = ID_CARD_ASPECT, True
    else:
        aspect, auto_aspect = float(args.aspect), False

    options = RectifyOptions(
        aspect=aspect,
        auto_aspect=auto_aspect,
        white_balance=args.white_balance,
        flatten=not args.no_flatten,
        clahe=not args.no_clahe,
        clahe_clip=args.clahe_clip,
        clahe_tiles=args.clahe_tiles,
        ocr=args.ocr,
    )
    if args.corners:
        try:
            options.manual_corners = parse_corner_string(args.corners)
        except ValueError as error:
            parser.error(str(error))

    output_path = Path(args.output) if args.output else _default_output(input_path)

    if args.ocr and not ocr_is_available():
        print(
            f"Text recognition requested but unavailable: {unavailable_reason()}. "
            "Skipping the OCR stage.",
            file=sys.stderr,
        )

    try:
        result = process_file(
            input_path,
            output_path,
            options,
            rectified_path=args.rectified_output,
        )
    except TagRectError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.debug_dir:
        debug_dir = Path(args.debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        source = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        overlay = detection_overlay(source, result.quad)
        cv2.imwrite(str(debug_dir / f"{input_path.stem}_detection.jpg"), overlay)
        cv2.imwrite(str(debug_dir / f"{input_path.stem}_rectified.jpg"), result.rectified)
        cv2.imwrite(str(debug_dir / f"{input_path.stem}_enhanced.jpg"), result.enhanced)

    summary = result.as_dict()
    summary["input"] = str(input_path)
    summary["output"] = str(output_path)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Input:      {input_path}")
        print(f"Method:     {result.method}")
        print(f"Output size: {result.size[0]}x{result.size[1]} px (aspect {result.aspect:.3f})")
        print(f"Output:     {output_path}")
        if result.ocr_text is not None:
            print("Text:")
            print(result.ocr_text if result.ocr_text else "(nothing recognised)")
    return 0

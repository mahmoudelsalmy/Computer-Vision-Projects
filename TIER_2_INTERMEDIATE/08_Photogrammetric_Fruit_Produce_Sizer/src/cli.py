"""Command line interface for the produce sizer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from . import calibration as calibration_module
from . import pipeline
from . import segmentation as segmentation_module

EXIT_OK = 0
EXIT_BAD_INPUT = 2
EXIT_CALIBRATION_FAILED = 3
EXIT_NO_PRODUCE = 4
EXIT_BAD_ARGUMENTS = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="produce-sizer",
        description=(
            "Measure produce dimensions in millimetres from a single image that "
            "contains a reference marker of known size on the same plane."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", help="input image path")
    parser.add_argument(
        "--marker",
        choices=["aruco", "square", "manual", "scalar"],
        default="aruco",
        help=(
            "reference type: an ArUco marker, a plain black square, four corners "
            "supplied by hand, or the legacy hand-measured scalar scale"
        ),
    )
    parser.add_argument(
        "--marker-side-mm",
        type=float,
        default=calibration_module.DEFAULT_MARKER_SIDE_MM,
        help="true side length of the printed reference marker in millimetres",
    )
    parser.add_argument(
        "--marker-id", type=int, default=calibration_module.DEFAULT_MARKER_ID,
        help="ArUco marker id to look for",
    )
    parser.add_argument(
        "--aruco-dictionary",
        default=calibration_module.DEFAULT_ARUCO_DICTIONARY,
        help="OpenCV ArUco dictionary name",
    )
    parser.add_argument(
        "--reference-corners",
        default=None,
        help='manual marker corners as "x,y;x,y;x,y;x,y" in printed order',
    )
    parser.add_argument(
        "--reference-width-mm", type=float, default=None,
        help="scalar fallback: true width of the reference in millimetres",
    )
    parser.add_argument(
        "--reference-pixels", type=float, default=None,
        help="scalar fallback: width of the reference in pixels",
    )
    parser.add_argument(
        "--colors", default=",".join(segmentation_module.DEFAULT_COLORS),
        help="comma-separated colour profiles: " + ", ".join(sorted(segmentation_module.COLOR_PROFILES)),
    )
    parser.add_argument("--min-area-mm2", type=float, default=150.0,
                        help="smallest accepted item area in square millimetres")
    parser.add_argument("--min-solidity", type=float, default=0.55,
                        help="smallest accepted contour solidity")
    parser.add_argument("--px-per-mm", type=float, default=4.0,
                        help="pixel density of the rectified working image")
    parser.add_argument("--max-output-px", type=int, default=4000,
                        help="longest side of the rectified working image")
    parser.add_argument("--no-split-touching", action="store_true",
                        help="do not split touching items with a watershed")
    parser.add_argument("--out-dir", default="data/output",
                        help="directory for rectified, mask, annotated and JSON output")
    parser.add_argument("--json", action="store_true",
                        help="print the result as JSON instead of a table")
    parser.add_argument("--quiet", action="store_true", help="suppress the summary line")
    return parser


def _parse_corners(text: str) -> List[List[float]]:
    points: List[List[float]] = []
    for chunk in text.replace("|", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(",")
        if len(parts) != 2:
            raise ValueError(f"could not parse corner '{chunk}', expected x,y")
        points.append([float(parts[0]), float(parts[1])])
    if len(points) != 4:
        raise ValueError(f"expected 4 corners, got {len(points)}")
    return points


def read_image(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    if image.size == 0:
        raise ValueError(f"image is empty: {path}")
    return image


def make_calibration(args: argparse.Namespace, image: np.ndarray):
    if args.marker == "aruco":
        return calibration_module.calibrate_from_image(
            image,
            marker="aruco",
            marker_side_mm=args.marker_side_mm,
            marker_id=args.marker_id,
            dictionary=args.aruco_dictionary,
        )
    if args.marker == "square":
        return calibration_module.calibrate_from_image(
            image, marker="square", marker_side_mm=args.marker_side_mm
        )
    if args.marker == "manual":
        if not args.reference_corners:
            raise ValueError("--marker manual requires --reference-corners")
        return calibration_module.calibrate_manual(
            _parse_corners(args.reference_corners), args.marker_side_mm, image.shape
        )
    if args.marker == "scalar":
        if args.reference_width_mm is None or args.reference_pixels is None:
            raise ValueError(
                "--marker scalar requires --reference-width-mm and --reference-pixels"
            )
        return calibration_module.scalar_calibration(
            args.reference_width_mm, args.reference_pixels, image.shape
        )
    raise ValueError(f"unsupported marker type: {args.marker}")


def format_table(measurements: Sequence) -> str:
    header = (
        f"{'#':>2}  {'width_mm':>9}  {'height_mm':>9}  "
        f"{'equiv_dia_mm':>12}  {'area_mm2':>9}  {'centre_mm':>16}"
    )
    lines = [header, "-" * len(header)]
    for item in measurements:
        centre = f"({item.centroid_mm[0]:.1f}, {item.centroid_mm[1]:.1f})"
        lines.append(
            f"{item.index:>2}  {item.width_mm:>9.2f}  {item.height_mm:>9.2f}  "
            f"{item.equivalent_diameter_mm:>12.2f}  {item.area_mm2:>9.1f}  {centre:>16}"
        )
    return "\n".join(lines)


def write_outputs(result: pipeline.AnalysisResult, image: np.ndarray, out_dir: str,
                  params: pipeline.AnalysisParams) -> dict:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / "rectified.png"), result.rectified)
    cv2.imwrite(str(directory / "mask.png"), result.segmentation.mask)
    cv2.imwrite(str(directory / "annotated.png"), pipeline.annotate(image, result, params))
    payload = result.as_dict()
    with open(directory / "measurements.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        image = read_image(args.image)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        calibration = make_calibration(args, image)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_BAD_ARGUMENTS
    except calibration_module.CalibrationError as error:
        print(f"error: calibration failed: {error}", file=sys.stderr)
        return EXIT_CALIBRATION_FAILED
    params = pipeline.AnalysisParams(
        colors=tuple(c.strip() for c in args.colors.split(",") if c.strip()),
        min_area_mm2=args.min_area_mm2,
        min_solidity=args.min_solidity,
        px_per_mm=args.px_per_mm,
        max_output_px=args.max_output_px,
        split_touching=not args.no_split_touching,
    )
    try:
        result = pipeline.analyze(image, calibration, params)
    except segmentation_module.SegmentationError as error:
        print(f"error: segmentation failed: {error}", file=sys.stderr)
        return EXIT_BAD_ARGUMENTS
    payload = write_outputs(result, image, args.out_dir, params)
    if args.json:
        print(json.dumps(payload, indent=2))
    elif not args.quiet:
        print(
            f"marker={calibration.marker_type} "
            f"mm_per_px={calibration.mm_per_px:.4f} "
            f"tilt={calibration.tilt_deg:.1f}deg "
            f"items={len(result.measurements)}"
        )
        if result.measurements:
            print(format_table(result.measurements))
    if not result.measurements:
        print("warning: no produce found", file=sys.stderr)
        return EXIT_NO_PRODUCE
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

"""Command line interface for the panorama stitcher."""

from __future__ import annotations

import argparse
import sys

from src.errors import StitchingError
from src.features import DEFAULT_N_FEATURES, DEFAULT_RATIO
from src.homography import DEFAULT_RANSAC_THRESHOLD
from src.stitch import stitch_files
from src.warp import BLEND_METHODS, DEFAULT_MULTIBAND_LEVELS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panorama",
        description=(
            "Stitch two or more overlapping photos into one panorama using ORB features, "
            "RANSAC homographies and seam blending."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        metavar="IMAGE",
        help="input images in left-to-right order; at least two are required",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="data/output/panorama.jpg",
        help="output panorama path (default: data/output/panorama.jpg)",
    )
    parser.add_argument(
        "--blend",
        choices=BLEND_METHODS,
        default="feather",
        help="seam blending method (default: feather)",
    )
    parser.add_argument(
        "--multiband-levels",
        type=int,
        default=DEFAULT_MULTIBAND_LEVELS,
        help=f"pyramid levels for multiband blending (default: {DEFAULT_MULTIBAND_LEVELS})",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=DEFAULT_RATIO,
        help=f"Lowe ratio-test threshold (default: {DEFAULT_RATIO})",
    )
    parser.add_argument(
        "--features",
        type=int,
        default=DEFAULT_N_FEATURES,
        help=f"ORB features per image (default: {DEFAULT_N_FEATURES})",
    )
    parser.add_argument(
        "--ransac-threshold",
        type=float,
        default=DEFAULT_RANSAC_THRESHOLD,
        help=f"RANSAC reprojection threshold in pixels (default: {DEFAULT_RANSAC_THRESHOLD})",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=None,
        help="downscale inputs so the longest side is at most this many pixels",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="keep the full canvas, including uncovered borders",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="print only errors",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)

    if len(arguments.inputs) < 2:
        parser.error("at least two input images are required")

    try:
        result = stitch_files(
            arguments.inputs,
            arguments.output,
            blend_method=arguments.blend,
            ratio=arguments.ratio,
            n_features=arguments.features,
            ransac_threshold=arguments.ransac_threshold,
            multiband_levels=arguments.multiband_levels,
            crop=not arguments.no_crop,
            max_dim=arguments.max_dim,
        )
    except StitchingError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if not arguments.quiet:
        for report in result.pairs:
            print(
                f"pair {report.left}-{report.right}: {report.matches} matches, "
                f"{report.inliers} inliers ({report.inlier_ratio:.0%})"
            )
        print(f"panorama: {result.canvas.width}x{result.canvas.height} px, blend={result.blend}")
        print(f"saved: {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

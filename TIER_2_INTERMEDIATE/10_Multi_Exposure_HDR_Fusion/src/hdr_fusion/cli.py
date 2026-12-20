"""Command-line interface.

Examples
--------
Merge a bracket whose EXIF carries the exposure times::

    python src/main.py shots/*.jpg -o data/output/fused.jpg

Merge a bracket with no usable EXIF, giving the times explicitly::

    python src/main.py dark.jpg mid.jpg bright.jpg --exposures 1/2000,1/250,1/30

Pick a tone mapper and its parameters::

    python src/main.py shots/*.jpg --tonemap log --bias 8 --gamma 2.4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .exposure import ExposureError
from .io import ImageLoadError, save_image
from .pipeline import format_report, run_pipeline
from .tonemap import (
    DEFAULT_BIAS,
    DEFAULT_GAMMA,
    DEFAULT_KEY,
    DEFAULT_SATURATION,
    DEFAULT_TONEMAP,
    DEFAULT_WHITE_PERCENTILE,
    TONE_MAPPERS,
)

DEFAULT_OUTPUT = "data/output/fused.jpg"


def _split_exposures(text: str) -> list:
    parts = [part.strip() for part in text.replace(";", ",").replace(" ", ",").split(",")]
    return [part for part in parts if part]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdr-fusion",
        description=(
            "Fuse a bracketed exposure set into one image. Exposure times are read "
            "from EXIF; if they are missing the run stops unless --exposures is given."
        ),
    )
    parser.add_argument("images", nargs="+", help="bracket frames (any order)")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT,
                        help=f"output image path (default: {DEFAULT_OUTPUT})")
    parser.add_argument(
        "--exposures",
        default=None,
        help=(
            "exposure times in seconds, in the same order as the images, for example "
            "'1/2000,1/250,1/30'. Overrides EXIF. Required when the files carry no EXIF "
            "exposure time."
        ),
    )
    parser.add_argument("--tonemap", choices=TONE_MAPPERS, default=DEFAULT_TONEMAP,
                        help=f"tone mapper (default: {DEFAULT_TONEMAP})")
    parser.add_argument("--key", type=float, default=DEFAULT_KEY,
                        help=f"reinhard middle-grey key (default: {DEFAULT_KEY})")
    parser.add_argument("--white", type=float, default=None,
                        help="reinhard white point in radiance units (default: from --white-percentile)")
    parser.add_argument("--white-percentile", type=float, default=DEFAULT_WHITE_PERCENTILE,
                        help=f"percentile mapped to white (default: {DEFAULT_WHITE_PERCENTILE})")
    parser.add_argument("--saturation", type=float, default=DEFAULT_SATURATION,
                        help=f"colour saturation, 0 grey to 1 as captured (default: {DEFAULT_SATURATION})")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA,
                        help=f"display encoding gamma (default: {DEFAULT_GAMMA})")
    parser.add_argument("--bias", type=float, default=DEFAULT_BIAS,
                        help=f"log tone-map bias (default: {DEFAULT_BIAS})")
    parser.add_argument("--radiance-out", default=None,
                        help="optional path for the merged radiance map (.hdr)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--quiet", action="store_true", help="print nothing on success")
    parser.add_argument("--version", action="version", version=f"hdr-fusion {__version__}")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    exposures = _split_exposures(args.exposures) if args.exposures else None
    tonemap_kwargs = {
        "key": args.key,
        "white": args.white,
        "white_percentile": args.white_percentile,
        "saturation": args.saturation,
        "gamma": args.gamma,
        "bias": args.bias,
    }

    try:
        result = run_pipeline(
            args.images, exposures=exposures, method=args.tonemap, **tonemap_kwargs
        )
        save_image(args.output, result.ldr)
        if args.radiance_out:
            save_image(args.radiance_out, result.radiance)
    except (ExposureError, ImageLoadError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.json:
        payload = result.report()
        payload["output"] = str(Path(args.output))
        if args.radiance_out:
            payload["radiance_output"] = str(Path(args.radiance_out))
        print(json.dumps(payload, indent=2))
    elif not args.quiet:
        print(format_report(result))
        print()
        print(f"Wrote {args.output}")
        if args.radiance_out:
            print(f"Wrote {args.radiance_out}")
    return 0

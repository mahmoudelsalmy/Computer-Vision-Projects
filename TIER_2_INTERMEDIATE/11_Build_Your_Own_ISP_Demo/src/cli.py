"""Command-line interface for the mini-ISP demo.

Examples
--------
Run the pipeline on a Bayer dump::

    python src/cli.py run --input data/input/raw.tiff --pattern RGGB -o out.png

Generate a synthetic scene and its mosaic, then run the pipeline on it::

    python src/cli.py synthetic --out-dir data/output

Walk through every stage in the terminal::

    python src/cli.py step --synthetic --out-dir data/output/stages

Reproduce the reported measurements::

    python src/cli.py evaluate --out docs/results --seed 7

Run the same pipeline on a real camera RAW file (needs rawpy)::

    python src/cli.py real --raw data/input/raw.cr3 --out docs/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

import cfa
import realraw
import stages
import synth
from pipeline import ISPConfig, run_pipeline
from stepthrough import run_step_through

EXIT_INPUT_ERROR = 2


def load_mosaic(path: str | Path, pattern: str) -> tuple[np.ndarray, int | None]:
    """Load a single-channel Bayer mosaic, or mosaic a colour image.

    Returns the mosaic as float32 plus the sensor white level inferred from the
    stored bit depth (``None`` when it cannot be inferred).
    """
    location = Path(path)
    if not location.exists():
        raise FileNotFoundError(f"input file not found: {location}")
    image = cv2.imread(str(location), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not decode {location} as an image")

    white_level: int | None = None
    if image.dtype == np.uint8:
        white_level = 255
    elif image.dtype == np.uint16:
        white_level = 65535

    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image[:, :, 0]
        else:
            print(
                f"note: {location} is a colour image; mosaicking it with {pattern} "
                "to simulate a sensor with that CFA",
                file=sys.stderr,
            )
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return cfa.mosaic(rgb, pattern).astype(np.float32), 255
    if image.ndim != 2:
        raise ValueError(f"unsupported image layout {image.shape} in {location}")
    return image.astype(np.float32), white_level


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pattern", default="RGGB", choices=cfa.PATTERNS, help="CFA layout")
    parser.add_argument(
        "--demosaic",
        default="malvar",
        choices=tuple(stages.DEMOSAIC_METHODS),
        help="demosaic implementation",
    )
    parser.add_argument(
        "--wb", default="gray_world", choices=stages.WB_METHODS, help="white-balance estimator"
    )
    parser.add_argument(
        "--wb-gains",
        default=None,
        help="R,G,B gains used when --wb fixed, e.g. the multipliers a camera recorded",
    )
    parser.add_argument("--gamma", type=float, default=1.0 / 2.2, help="gamma exponent")
    parser.add_argument("--black-level", type=float, default=0.0, help="sensor black pedestal")
    parser.add_argument(
        "--white-level", type=float, default=None, help="sensor white level (default: from bit depth)"
    )
    parser.add_argument(
        "--sharpen", type=float, default=0.0, help="unsharp-mask amount (0 disables the stage)"
    )


def _parse_triple(text: str, what: str) -> tuple[float, float, float]:
    parts = [part.strip() for part in str(text).replace(";", ",").split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError(f"{what} needs three comma-separated values, got {text!r}")
    return float(parts[0]), float(parts[1]), float(parts[2])


def _parse_pair(text: str, what: str) -> tuple[int, int]:
    parts = [part.strip() for part in str(text).replace(";", ",").replace("x", ",").split(",") if part.strip()]
    if len(parts) != 2:
        raise ValueError(f"{what} needs two comma- or x-separated values, got {text!r}")
    return int(parts[0]), int(parts[1])


def _white_balance_options(args: argparse.Namespace) -> dict:
    supplied = getattr(args, "wb_gains", None)
    if supplied is None:
        if args.wb == "fixed":
            raise ValueError("--wb fixed needs --wb-gains R,G,B")
        return {}
    return {"gains": _parse_triple(supplied, "--wb-gains")}


def _config_from_args(args: argparse.Namespace, white_level: int | None = 255) -> ISPConfig:
    level = args.white_level if args.white_level is not None else (white_level or 255)
    return ISPConfig(
        pattern=args.pattern,
        black_level=args.black_level,
        white_level=level,
        demosaic=args.demosaic,
        white_balance=args.wb,
        white_balance_options=_white_balance_options(args),
        gamma=args.gamma,
        sharpen_amount=args.sharpen,
    )


def _synthetic_scene(args: argparse.Namespace) -> np.ndarray:
    return synth.make_ground_truth(
        height=getattr(args, "height", 240), width=getattr(args, "width", 320), seed=args.seed
    )


def _input_mosaic(args: argparse.Namespace) -> tuple[np.ndarray, int | None]:
    if getattr(args, "synthetic", False):
        scene = _synthetic_scene(args)
        return cfa.mosaic(scene, args.pattern).astype(np.float32), 255
    return load_mosaic(args.input, args.pattern)


def command_run(args: argparse.Namespace) -> int:
    raw, white_level = _input_mosaic(args)
    config = _config_from_args(args, white_level)
    run = run_pipeline(raw, config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), run.final_uint8()):
        raise ValueError(f"could not write {output}")
    print(f"saved {output} ({run.final_uint8().shape[1]}x{run.final_uint8().shape[0]})")
    return 0


def command_synthetic(args: argparse.Namespace) -> int:
    destination = Path(args.out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    scene = _synthetic_scene(args)
    mosaic = cfa.mosaic(scene, args.pattern)
    config = _config_from_args(args, 255)
    run = run_pipeline(mosaic.astype(np.float32), config)

    cv2.imwrite(str(destination / "synthetic_ground_truth.png"), cv2.cvtColor(scene, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(destination / "synthetic_bayer_mosaic.png"), mosaic.astype(np.uint8))
    cv2.imwrite(
        str(destination / "synthetic_pipeline_output.png"),
        cv2.cvtColor(run.final_uint8(), cv2.COLOR_RGB2BGR),
    )
    print(f"scene {scene.shape[1]}x{scene.shape[0]}, pattern {args.pattern}, seed {args.seed}")
    print(f"written to {destination}")
    return 0


def command_sheet(args: argparse.Namespace) -> int:
    import figures

    raw, white_level = _input_mosaic(args)
    config = _config_from_args(args, white_level)
    run = run_pipeline(raw, config)
    reference = None
    if getattr(args, "synthetic", False):
        reference = _synthetic_scene(args)
    output = Path(args.output)
    figures.plot_stage_sheet(run, output, reference=reference)
    print(f"saved {output}")
    return 0


def command_step(args: argparse.Namespace) -> int:
    raw, white_level = _input_mosaic(args)
    config = _config_from_args(args, white_level)
    run_step_through(raw, config, args.out_dir, interactive=not args.no_wait)
    return 0


def command_real(args: argparse.Namespace) -> int:
    import evaluate_real

    width, height = _parse_pair(args.crop_size, "--crop-size")
    left = top = None
    if args.crop_origin:
        left, top = _parse_pair(args.crop_origin, "--crop-origin")
    return evaluate_real.main(
        raw_path=args.raw,
        output_dir=args.out,
        crop_width=width,
        crop_height=height,
        top=top,
        left=left,
        source_note=args.source_note,
        make_figures=not args.skip_figures,
    )


def command_evaluate(args: argparse.Namespace) -> int:
    import evaluate

    return evaluate.main(
        output_dir=args.out,
        seed=args.seed,
        height=args.height,
        width=args.width,
        make_figures=not args.skip_figures,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="isp-demo",
        description="Minimal camera ISP: Bayer synthesis, demosaic, white balance, gamma.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run the pipeline on one image")
    run_parser.add_argument("--input", required=False, help="Bayer mosaic or colour image")
    run_parser.add_argument("-o", "--output", default="data/output/isp.png", help="output PNG")
    run_parser.add_argument("--synthetic", action="store_true", help="use the synthetic scene")
    run_parser.add_argument("--seed", type=int, default=7)
    run_parser.add_argument("--height", type=int, default=240)
    run_parser.add_argument("--width", type=int, default=320)
    _add_config_arguments(run_parser)
    run_parser.set_defaults(func=command_run)

    synthetic_parser = subparsers.add_parser(
        "synthetic", help="write the synthetic scene, its mosaic and the pipeline output"
    )
    synthetic_parser.add_argument("--out-dir", default="data/output")
    synthetic_parser.add_argument("--seed", type=int, default=7)
    synthetic_parser.add_argument("--height", type=int, default=240)
    synthetic_parser.add_argument("--width", type=int, default=320)
    _add_config_arguments(synthetic_parser)
    synthetic_parser.set_defaults(func=command_synthetic)

    sheet_parser = subparsers.add_parser("sheet", help="write a stage-by-stage figure")
    sheet_parser.add_argument("--input")
    sheet_parser.add_argument("--synthetic", action="store_true")
    sheet_parser.add_argument("-o", "--output", default="docs/results/stage_sheet.png")
    sheet_parser.add_argument("--seed", type=int, default=7)
    sheet_parser.add_argument("--height", type=int, default=240)
    sheet_parser.add_argument("--width", type=int, default=320)
    _add_config_arguments(sheet_parser)
    sheet_parser.set_defaults(func=command_sheet)

    step_parser = subparsers.add_parser("step", help="walk through the stages in the terminal")
    step_parser.add_argument("--input")
    step_parser.add_argument("--synthetic", action="store_true")
    step_parser.add_argument("--out-dir", default="data/output/stages")
    step_parser.add_argument("--no-wait", action="store_true", help="do not pause between stages")
    step_parser.add_argument("--seed", type=int, default=7)
    step_parser.add_argument("--height", type=int, default=240)
    step_parser.add_argument("--width", type=int, default=320)
    _add_config_arguments(step_parser)
    step_parser.set_defaults(func=command_step)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="measure demosaic, white balance, gamma and sharpening"
    )
    evaluate_parser.add_argument("--out", default="docs/results")
    evaluate_parser.add_argument("--seed", type=int, default=7)
    evaluate_parser.add_argument("--height", type=int, default=240)
    evaluate_parser.add_argument("--width", type=int, default=320)
    evaluate_parser.add_argument("--skip-figures", action="store_true")
    evaluate_parser.set_defaults(func=command_evaluate)

    real_parser = subparsers.add_parser(
        "real", help="measure the pipeline on a real camera RAW file (needs rawpy)"
    )
    real_parser.add_argument("--raw", required=True, help="path to a RAW file, not committed")
    real_parser.add_argument("--out", default="docs/results")
    real_parser.add_argument(
        "--crop-size", default="2048x1536", help="WIDTHxHEIGHT crop of the sensor frame"
    )
    real_parser.add_argument(
        "--crop-origin", default=None, help="LEFT,TOP of the crop (default: centred)"
    )
    real_parser.add_argument(
        "--source-note", default="", help="provenance note recorded in the results file"
    )
    real_parser.add_argument("--skip-figures", action="store_true")
    real_parser.set_defaults(func=command_real)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "input", None) is None and not getattr(args, "synthetic", False):
        if args.command in {"run", "sheet", "step"}:
            parser.error(f"{args.command} needs --input PATH or --synthetic")
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, KeyError, realraw.RawReadError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INPUT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())

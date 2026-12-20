"""Reproducible benchmark of the HDR fusion pipeline against ground truth.

The benchmark synthesises scenes whose radiance map is known exactly, renders a
bracket from each one through a known camera response with clipping, sensor noise
and 8-bit quantisation, writes the frames as JPEGs carrying EXIF exposure times,
and then runs three pipelines on those files:

``naive_original``
    The original script: invented exposure times (1/16, 1/4, 1.0 or a geometric
    spacing), no linearisation, OpenCV Debevec merge and Reinhard at gamma 1.5.
``fixed_invented_times``
    The current pipeline, but fed the same invented exposure times. This isolates
    what the exposure metadata alone is worth.
``fixed_exif_times``
    The current pipeline reading the real exposure times from the JPEG EXIF.

Every run is measured against the radiance map the frames were rendered from.

Usage
-----
    python scripts/benchmark.py --scenes 30 --seed 20261220

Outputs are written to ``docs/results/``: a JSON record with every per-scene
number, a Markdown table, and the console summary.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hdr_fusion.baseline import invented_exposure_times, reference_image, run_baseline  # noqa: E402
from hdr_fusion.exposure import MissingExposureMetadataError  # noqa: E402
from hdr_fusion.io import codes_to_linear, luminance  # noqa: E402
from hdr_fusion.metrics import clipping_fractions, log_error_stats, psnr, range_in_stops  # noqa: E402
from hdr_fusion.pipeline import run_pipeline  # noqa: E402
from hdr_fusion.synthetic import (  # noqa: E402
    RESPONSE_DEVIANT,
    RESPONSE_SRGB,
    bracket_times,
    render_bracket,
    scene_range_stops,
    synthetic_scene,
    write_jpeg_with_exif,
)
from hdr_fusion.tonemap import (  # noqa: E402
    DEFAULT_BIAS,
    DEFAULT_GAMMA,
    DEFAULT_KEY,
    DEFAULT_SATURATION,
    DEFAULT_TONEMAP,
    DEFAULT_WHITE_PERCENTILE,
    tone_map,
)

PIPELINES = ("naive_original", "fixed_invented_times", "fixed_exif_times")
TOLERANCE_STOPS = 0.5
DEFAULT_SEED = 20261220
DEFAULT_SCENES = 30

TONEMAP_KWARGS = {
    "key": DEFAULT_KEY,
    "white": None,
    "white_percentile": DEFAULT_WHITE_PERCENTILE,
    "saturation": DEFAULT_SATURATION,
    "gamma": DEFAULT_GAMMA,
    "bias": DEFAULT_BIAS,
}


def scene_rngs(seed: int, index: int, stream: int) -> np.random.Generator:
    """Deterministic per-scene generator, so a single scene can be reproduced alone."""
    return np.random.default_rng([int(seed), int(index), int(stream)])


def build_scene(seed: int, index: int, height: int, width: int, response: str = RESPONSE_SRGB):
    """Return ``(radiance, times, frames)`` for one benchmark scene."""
    radiance = synthetic_scene(scene_rngs(seed, index, 1), height, width)
    times = bracket_times(scene_rngs(seed, index, 2), radiance)
    frames = render_bracket(radiance, times, scene_rngs(seed, index, 3), response=response)
    return radiance, times, frames


def valid_dynamic_range(estimate: np.ndarray, reference: np.ndarray,
                        tolerance: float = TOLERANCE_STOPS) -> tuple:
    """Scene range over which ``estimate`` reproduces ``reference`` within tolerance.

    The estimate is first scaled by the median ratio, because the absolute scale
    of a radiometric merge is not observable from the bracket. A pixel counts as
    recovered when its value is within ``tolerance`` stops of the reference after
    that scaling. The returned range is the 1st to 99th percentile of the
    reference radiance over the recovered pixels, in stops.

    Returns ``(range_stops, recovered_fraction)``.
    """
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    valid = np.isfinite(estimate) & np.isfinite(reference) & (estimate > 0) & (reference > 0)
    if valid.sum() < 256:
        return float("nan"), 0.0
    ratio = estimate[valid] / reference[valid]
    scale = float(np.median(ratio))
    if not np.isfinite(scale) or scale <= 0.0:
        return float("nan"), 0.0
    error = np.abs(np.log2(ratio / scale))
    mask = np.zeros(estimate.shape, dtype=bool)
    mask[valid] = error <= tolerance
    return range_in_stops(reference, mask, low=1.0, high=99.0), float(mask.mean())


def single_frame_dynamic_range(frames, times, ground_truth_luminance: np.ndarray,
                               tolerance: float = TOLERANCE_STOPS) -> float:
    """Best valid dynamic range any single frame of the bracket achieves."""
    best = float("nan")
    for frame, exposure in zip(frames, times):
        estimate = luminance(codes_to_linear(frame)) / float(exposure)
        value, _ = valid_dynamic_range(estimate, ground_truth_luminance, tolerance)
        if np.isfinite(value) and (not np.isfinite(best) or value > best):
            best = value
    return best


def evaluate_output(name: str, radiance_estimate: np.ndarray, display: np.ndarray,
                    reference_display: np.ndarray, ground_truth_luminance: np.ndarray,
                    single_range: float, tolerance: float = TOLERANCE_STOPS) -> dict:
    """All metrics for one pipeline on one scene."""
    clipping = clipping_fractions(display)
    dr, recovered = valid_dynamic_range(
        luminance(radiance_estimate), ground_truth_luminance, tolerance
    )
    error = log_error_stats(luminance(radiance_estimate), ground_truth_luminance)
    return {
        "pipeline": name,
        "clipped_high": clipping["clipped_high"],
        "clipped_low": clipping["clipped_low"],
        "dr_valid_stops": dr,
        "dr_gain_stops": (dr - single_range) if np.isfinite(dr) and np.isfinite(single_range) else float("nan"),
        "recovered_fraction": recovered,
        "log_rmse_stops": error["log_rmse"],
        "radiance_scale": error["scale"],
        "psnr_db": psnr(reference_display, display),
    }


def run_one_scene(seed: int, index: int, height: int, width: int, workdir: Path,
                  response: str = RESPONSE_SRGB, tolerance: float = TOLERANCE_STOPS) -> dict:
    """Build one scene, render and write its bracket, run every pipeline on it."""
    radiance, times, frames = build_scene(seed, index, height, width, response=response)
    paths = []
    for frame_index, (frame, exposure) in enumerate(zip(frames, times)):
        path = workdir / f"scene{index:03d}_frame{frame_index}.jpg"
        write_jpeg_with_exif(path, frame, float(exposure))
        paths.append(str(path))

    ground_truth_luminance = luminance(radiance)
    record = {
        "scene": int(index),
        "response": response,
        "frames": int(len(frames)),
        "exposure_seconds": [float(t) for t in times],
        "exposure_span_stops": float(np.log2(times.max() / times.min())),
        "scene_range_stops": scene_range_stops(radiance),
        "inputs": [
            dict(clipping_fractions(frame), exposure_seconds=float(t))
            for frame, t in zip(frames, times)
        ],
        "brightest_input_clipped_high": float(
            clipping_fractions(frames[int(np.argmax(times))])["clipped_high"]
        ),
        "darkest_input_clipped_low": float(
            clipping_fractions(frames[int(np.argmin(times))])["clipped_low"]
        ),
        "single_frame_dr_stops": single_frame_dynamic_range(frames, times, ground_truth_luminance, tolerance),
        "runs": {},
        "errors": {},
    }

    reference_display = tone_map(radiance, method=DEFAULT_TONEMAP, **TONEMAP_KWARGS)

    # 1. The original baseline: invented times, its own tone map.
    started = time.perf_counter()
    try:
        baseline = run_baseline(paths)
        record["runs"]["naive_original"] = evaluate_output(
            "naive_original",
            baseline.radiance,
            baseline.ldr,
            reference_image(radiance),
            ground_truth_luminance,
            record["single_frame_dr_stops"],
            tolerance,
        )
    except Exception as error:  # pragma: no cover - recorded, not raised
        record["errors"]["naive_original"] = f"{type(error).__name__}: {error}"
    record.setdefault("timings", {})["naive_original"] = time.perf_counter() - started

    # 2. The pipeline, forced onto the same invented times.
    started = time.perf_counter()
    try:
        result = run_pipeline(
            paths,
            exposures=[float(v) for v in invented_exposure_times(len(paths))],
            method=DEFAULT_TONEMAP,
            **TONEMAP_KWARGS,
        )
        record["runs"]["fixed_invented_times"] = evaluate_output(
            "fixed_invented_times",
            result.radiance,
            result.ldr,
            reference_display,
            ground_truth_luminance,
            record["single_frame_dr_stops"],
            tolerance,
        )
    except Exception as error:  # pragma: no cover - recorded, not raised
        record["errors"]["fixed_invented_times"] = f"{type(error).__name__}: {error}"
    record.setdefault("timings", {})["fixed_invented_times"] = time.perf_counter() - started

    # 3. The pipeline reading the real exposure times from EXIF.
    started = time.perf_counter()
    try:
        result = run_pipeline(paths, method=DEFAULT_TONEMAP, **TONEMAP_KWARGS)
        record["runs"]["fixed_exif_times"] = evaluate_output(
            "fixed_exif_times",
            result.radiance,
            result.ldr,
            reference_display,
            ground_truth_luminance,
            record["single_frame_dr_stops"],
            tolerance,
        )
        record["resolved_exposures"] = [float(t) for t in result.bracket.times]
        record["exposure_source"] = list(result.bracket.sources)
        record["merge_fallback_fraction"] = float(result.merge.fallback_fraction)
    except Exception as error:  # pragma: no cover - recorded, not raised
        record["errors"]["fixed_exif_times"] = f"{type(error).__name__}: {error}"
    record.setdefault("timings", {})["fixed_exif_times"] = time.perf_counter() - started

    for path in paths:
        Path(path).unlink(missing_ok=True)
    return record


def refusal_check(seed: int, index: int, height: int, width: int, workdir: Path) -> dict:
    """Confirm the pipeline refuses a bracket whose files carry no exposure time."""
    from PIL import Image

    radiance, times, frames = build_scene(seed, index, height, width)
    paths = []
    for frame_index, frame in enumerate(frames):
        path = workdir / f"noexif_{index:03d}_{frame_index}.jpg"
        Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB").save(str(path), quality=94)
        paths.append(str(path))
    outcome = {"raised": False, "exception": None, "message": None}
    try:
        run_pipeline(paths, method=DEFAULT_TONEMAP, **TONEMAP_KWARGS)
    except MissingExposureMetadataError as error:
        outcome = {
            "raised": True,
            "exception": type(error).__name__,
            "message": str(error),
            "missing_files": [Path(p).name for p in error.missing],
        }
    except Exception as error:  # pragma: no cover - would be a failure of the check
        outcome = {"raised": False, "exception": f"{type(error).__name__}: {error}", "message": None}
    for path in paths:
        Path(path).unlink(missing_ok=True)
    return outcome


def aggregate(records) -> dict:
    """Mean, standard deviation and median of every metric, per pipeline."""
    summary = {}
    for name in PIPELINES:
        values = {}
        for record in records:
            run = record["runs"].get(name)
            if not run:
                continue
            for key, value in run.items():
                if key == "pipeline":
                    continue
                values.setdefault(key, []).append(value)
        entry = {}
        for key, series in values.items():
            array = np.asarray(series, dtype=np.float64)
            finite = array[np.isfinite(array)]
            entry[key] = {
                "mean": float(np.mean(finite)) if finite.size else float("nan"),
                "std": float(np.std(finite)) if finite.size else float("nan"),
                "median": float(np.median(finite)) if finite.size else float("nan"),
                "min": float(np.min(finite)) if finite.size else float("nan"),
                "max": float(np.max(finite)) if finite.size else float("nan"),
                "n": int(finite.size),
            }
        summary[name] = entry

    inputs = {
        "scene_range_stops": [],
        "brightest_input_clipped_high": [],
        "darkest_input_clipped_low": [],
        "single_frame_dr_stops": [],
        "frames": [],
        "exposure_span_stops": [],
        "merge_fallback_fraction": [],
    }
    for record in records:
        for key in inputs:
            value = record.get(key)
            if value is not None:
                inputs[key].append(value)
    input_summary = {}
    for key, series in inputs.items():
        array = np.asarray(series, dtype=np.float64)
        finite = array[np.isfinite(array)]
        input_summary[key] = {
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "std": float(np.std(finite)) if finite.size else float("nan"),
            "median": float(np.median(finite)) if finite.size else float("nan"),
            "min": float(np.min(finite)) if finite.size else float("nan"),
            "max": float(np.max(finite)) if finite.size else float("nan"),
            "n": int(finite.size),
        }
    return {"pipelines": summary, "inputs": input_summary}


def format_pipeline_table(summary: dict) -> str:
    """Markdown table of the pipeline comparison."""
    rows = [
        "| Pipeline | Highlights clipped | Shadows clipped | Valid DR (stops) | DR gain vs best single frame (stops) | Radiance RMSE (stops) | PSNR vs reference (dB) |",
        "|---|---|---|---|---|---|---|",
    ]
    labels = {
        "naive_original": "Naive baseline (invented times)",
        "fixed_invented_times": "Pipeline, invented times",
        "fixed_exif_times": "Pipeline, EXIF times",
    }
    for name in PIPELINES:
        entry = summary["pipelines"].get(name, {})
        if not entry:
            rows.append(f"| {labels[name]} | not run | not run | not run | not run | not run | not run |")
            continue

        def cell(key, scale=1.0, digits=2):
            value = entry.get(key)
            if not value or not np.isfinite(value["mean"]):
                return "n/a"
            return f"{scale * value['mean']:.{digits}f} ± {scale * value['std']:.{digits}f}"

        rows.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                labels[name],
                cell("clipped_high", 100.0),
                cell("clipped_low", 100.0),
                cell("dr_valid_stops"),
                cell("dr_gain_stops"),
                cell("log_rmse_stops"),
                cell("psnr_db"),
            )
        )
    return "\n".join(rows)


def format_input_table(summary: dict) -> str:
    """Markdown table describing the brackets that were rendered."""
    inputs = summary["inputs"]
    rows = ["| Quantity | Mean ± std | Median | Range |", "|---|---|---|---|"]
    spec = [
        ("scene_range_stops", "Scene dynamic range (stops)", 1.0, 2),
        ("exposure_span_stops", "Bracket exposure span (stops)", 1.0, 2),
        ("brightest_input_clipped_high", "Brightest input, highlights clipped (%)", 100.0, 2),
        ("darkest_input_clipped_low", "Darkest input, shadows clipped (%)", 100.0, 2),
        ("single_frame_dr_stops", "Best single frame, valid DR (stops)", 1.0, 2),
        ("merge_fallback_fraction", "Channel values with no usable frame (%)", 100.0, 2),
    ]
    for key, label, scale, digits in spec:
        entry = inputs.get(key)
        if not entry or not np.isfinite(entry["mean"]):
            rows.append(f"| {label} | n/a | n/a | n/a |")
            continue
        rows.append(
            "| {} | {:.{d}f} ± {:.{d}f} | {:.{d}f} | {:.{d}f} to {:.{d}f} |".format(
                label,
                scale * entry["mean"],
                scale * entry["std"],
                scale * entry["median"],
                scale * entry["min"],
                scale * entry["max"],
                d=digits,
            )
        )
    return "\n".join(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=int, default=DEFAULT_SCENES, help="number of scenes (default 30)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"random seed (default {DEFAULT_SEED})")
    parser.add_argument("--width", type=int, default=320, help="scene width in pixels (default 320)")
    parser.add_argument("--height", type=int, default=240, help="scene height in pixels (default 240)")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE_STOPS,
                        help="recovered-radiance tolerance in stops (default 0.5)")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "docs" / "results"),
                        help="directory for the JSON and Markdown results")
    parser.add_argument("--skip-mismatch", action="store_true",
                        help="skip the camera-response mismatch sensitivity run")
    parser.add_argument("--keep-frames", action="store_true", help="keep the rendered JPEGs")
    args = parser.parse_args(argv)

    import cv2

    started = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="hdr-bench-"))
    records = []
    print(f"Running {args.scenes} scenes at {args.width}x{args.height}, seed {args.seed}")
    for index in range(args.scenes):
        record = run_one_scene(
            args.seed, index, args.height, args.width, workdir, RESPONSE_SRGB, args.tolerance
        )
        records.append(record)
        if (index + 1) % 5 == 0 or index == args.scenes - 1:
            print(f"  scene {index + 1}/{args.scenes}")

    summary = aggregate(records)
    check = refusal_check(args.seed, 0, args.height, args.width, workdir)

    mismatch = None
    if not args.skip_mismatch:
        print("Camera-response mismatch run (gamma 2.4 with a 1% black level, pipeline assumes sRGB)")
        mismatch_records = []
        for index in range(args.scenes):
            mismatch_records.append(
                run_one_scene(
                    args.seed, index, args.height, args.width, workdir, RESPONSE_DEVIANT, args.tolerance
                )
            )
        mismatch = aggregate(mismatch_records)

    if not args.keep_frames:
        shutil.rmtree(workdir, ignore_errors=True)

    elapsed = time.perf_counter() - started
    payload = {
        "generated_by": "scripts/benchmark.py",
        "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
        "seed": int(args.seed),
        "scenes": int(args.scenes),
        "image_size": {"width": int(args.width), "height": int(args.height)},
        "tolerance_stops": float(args.tolerance),
        "tonemap": {"method": DEFAULT_TONEMAP, **TONEMAP_KWARGS},
        "synthetic_camera": {
            "response": RESPONSE_SRGB,
            "noise": "Poisson-Gaussian, sigma = sqrt(0.35 * code + 0.8^2)",
            "quantisation": "8-bit, JPEG quality 94",
            "exposure_times": "read back from the JPEG EXIF written for each frame",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
        },
        "elapsed_seconds": elapsed,
        "summary": summary,
        "mismatch_summary": mismatch,
        "refusal_check": check,
        "per_scene": records,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2))

    table = format_pipeline_table(summary)
    inputs_table = format_input_table(summary)
    markdown = [
        "# Benchmark results",
        "",
        f"- Command: `python scripts/benchmark.py --scenes {args.scenes} --seed {args.seed} "
        f"--width {args.width} --height {args.height}`",
        f"- Seed: {args.seed}, scenes: {args.scenes}, frame size: {args.width}x{args.height}",
        f"- Tolerance for a recovered pixel: {args.tolerance} stops",
        f"- Runtime: {elapsed:.1f} s on {platform.platform()}",
        "",
        "## Brackets rendered",
        "",
        inputs_table,
        "",
        "## Pipeline comparison",
        "",
        table,
        "",
    ]
    if mismatch:
        markdown += [
            "## Camera-response mismatch",
            "",
            "Same scenes rendered through gamma 2.4 with a 1% black level while the pipeline still "
            "assumes sRGB. This isolates the cost of the response assumption.",
            "",
            format_pipeline_table(mismatch),
            "",
        ]
    markdown += [
        "## Refusal check",
        "",
        "One bracket was rewritten without EXIF. The pipeline stopped with "
        f"`{check.get('exception')}` instead of inventing times: raised = {check.get('raised')}.",
        "",
    ]
    markdown_path = out_dir / "benchmark.md"
    markdown_path.write_text("\n".join(markdown))

    print()
    print(inputs_table)
    print()
    print(table)
    if mismatch:
        print()
        print("Camera-response mismatch (pipeline assumes sRGB):")
        print(format_pipeline_table(mismatch))
    print()
    print(f"Refusal without EXIF: {check.get('raised')} ({check.get('exception')})")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    print(f"Total runtime {elapsed:.1f} s")

    failures = sum(len(record["errors"]) for record in records)
    if mismatch:
        failures += sum(len(record["errors"]) for record in mismatch_records)
    if failures:
        print(f"{failures} pipeline runs failed; see the JSON record")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

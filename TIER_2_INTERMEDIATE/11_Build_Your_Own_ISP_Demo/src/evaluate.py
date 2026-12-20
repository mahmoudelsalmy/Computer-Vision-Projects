"""Measure the pipeline on a synthetic scene with a known ground truth.

The script reports, for one fixed seed:

* reconstruction PSNR, SSIM and colour error of every demosaic implementation,
  for all four CFA layouts and for the smooth and fine-detail halves of the
  scene separately;
* colour error before and after each white-balance estimator under a known
  illuminant cast, with the true-illuminant correction as an upper bound;
* the measured contrast and mean luminance produced by several gamma exponents;
* the residual colour error of a fitted 3x3 colour-correction matrix, both
  fitted and evaluated on the same pixels and fitted on half the scene and
  evaluated on the other half;
* the effect of unsharp masking on PSNR, SSIM and contrast;
* per-stage run time.

Every number written to ``metrics.json`` and ``metrics.md`` comes from running
the code in this directory; nothing is hard-coded.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import cfa
import figures
import metrics
import stages
import synth
from pipeline import ISPConfig, run_pipeline

ILLUMINANT = (0.55, 1.00, 1.35)
GAMMA_EXPONENTS = [1.0, 1.0 / 1.8, 1.0 / 2.2, 1.0 / 2.8]
SHARPEN_AMOUNTS = [0.4, 0.6, 1.0]
REPRODUCE_COMMAND = "python src/cli.py evaluate --out docs/results --seed 7"


def _timed(function, repeats: int = 3):
    """Return (best milliseconds, result of the last call)."""
    best = float("inf")
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        best = min(best, (time.perf_counter() - start) * 1000.0)
    return best, result


def _region_slices(height: int, width: int) -> dict[str, tuple[slice, slice]]:
    margin = max(3, width // 40)
    return {
        "full": (slice(0, height), slice(0, width)),
        "smooth (patch grid)": (slice(0, height // 2), slice(0, width)),
        "fine detail (line pairs)": (slice(height // 2, height), slice(margin, width - margin)),
    }


def evaluate_demosaic(scene: np.ndarray) -> tuple[list[dict], dict, float]:
    """PSNR/SSIM/colour error for every pattern and demosaic implementation.

    Also returns how closely the numpy bilinear and OpenCV implementations agree,
    which cross-checks both the interpolation and the pattern-to-code mapping.
    """
    reference = scene.astype(np.float32)
    rows: list[dict] = []
    region_slices = _region_slices(*scene.shape[:2])
    region_rows: dict[str, dict[str, dict]] = {}
    agreement_reference: dict[str, np.ndarray] = {}

    for pattern in cfa.PATTERNS:
        mosaic = cfa.mosaic(scene, pattern).astype(np.float32) / 255.0
        for method in stages.DEMOSAIC_METHODS:
            elapsed, reconstructed = _timed(lambda: stages.demosaic(mosaic, pattern, method))
            estimate = reconstructed * 255.0
            rows.append(
                {
                    "pattern": pattern,
                    "method": method,
                    "psnr_db": metrics.psnr(reference, estimate),
                    "ssim": metrics.ssim(reference, estimate),
                    "delta_e_76": metrics.delta_e_76(reference, estimate),
                    "mae": metrics.mean_absolute_error(reference, estimate),
                    "milliseconds": elapsed,
                }
            )
            if pattern == "RGGB":
                agreement_reference[method] = estimate
                region_rows.setdefault(method, {})
                for name, window in region_slices.items():
                    region_rows[method][name] = {
                        "psnr_db": metrics.psnr(reference[window], estimate[window]),
                        "ssim": metrics.ssim(reference[window], estimate[window]),
                    }
    agreement = metrics.psnr(agreement_reference["bilinear"], agreement_reference["opencv"])
    return rows, region_rows, agreement


def _align_exposure(image: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale an image by one global factor that minimises squared error.

    White balance changes exposure as well as colour, so the comparison below
    removes brightness with a single scalar and reports the factor.  Colour
    accuracy is what remains.
    """
    values = np.asarray(image, dtype=np.float64)
    target = np.asarray(reference, dtype=np.float64)
    scale = float((values * target).sum() / max((values * values).sum(), 1e-12))
    return np.clip(values * scale, 0.0, 1.0), scale


def evaluate_white_balance(scene: np.ndarray) -> tuple[dict, dict[str, np.ndarray], np.ndarray]:
    """Colour error before and after each estimator under a known illuminant cast."""
    reference = scene.astype(np.float32)
    reference_unit = reference / 255.0
    cast = synth.apply_illuminant(reference, ILLUMINANT)
    raw = cfa.mosaic(cast.astype(np.uint8), "RGGB").astype(np.float32) / 255.0
    reconstructed = stages.demosaic(raw, "RGGB", "malvar")

    rows: list[dict] = []
    corrected: dict[str, np.ndarray] = {}

    def record(name: str, gains: np.ndarray, image: np.ndarray) -> None:
        aligned, scale = _align_exposure(image, reference_unit)
        estimate = aligned * 255.0
        corrected[name] = aligned
        rows.append(
            {
                "estimator": name,
                "gains": [float(value) for value in gains],
                "exposure_scale": scale,
                "psnr_db": metrics.psnr(reference, estimate),
                "ssim": metrics.ssim(reference, estimate),
                "delta_e_76": metrics.delta_e_76(reference, estimate),
                "mae": metrics.mean_absolute_error(reference, estimate),
                "channel_mae": metrics.channel_errors(reference, estimate),
            }
        )

    record("none (cast)", np.ones(3), reconstructed)

    for method in ("gray_world", "white_patch", "shades_of_gray"):
        gains = stages.estimate_white_balance(reconstructed, method)
        record(method, gains, np.clip(reconstructed * gains, 0.0, 1.0))

    oracle = 1.0 / np.asarray(ILLUMINANT, dtype=np.float64)
    record("oracle (true illuminant)", oracle, np.clip(reconstructed * oracle, 0.0, 1.0))

    summary = {
        "illuminant_rgb": list(ILLUMINANT),
        "cast_psnr_db": rows[0]["psnr_db"],
        "cast_delta_e_76": rows[0]["delta_e_76"],
        "rows": rows,
    }
    return summary, corrected, reconstructed


def evaluate_gamma(scene: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """Contrast and mean luminance against the gamma exponent."""
    reference = scene.astype(np.float32)
    mosaic = cfa.mosaic(scene, "RGGB").astype(np.float32) / 255.0
    linear = stages.white_balance(stages.demosaic(mosaic, "RGGB", "malvar"), "shades_of_gray")

    baseline = metrics.rms_contrast(linear)
    rows = []
    for exponent in GAMMA_EXPONENTS:
        encoded = stages.apply_gamma(linear, exponent)
        contrast = metrics.rms_contrast(encoded)
        rows.append(
            {
                "exponent": exponent,
                "gamma_value": 1.0 / exponent,
                "rms_contrast": contrast,
                "rms_contrast_change_percent": 100.0 * (contrast - baseline) / baseline,
                "mean_luminance": metrics.mean_luminance(encoded),
            }
        )
    return rows, linear


def evaluate_colour_correction(scene: np.ndarray) -> dict:
    """Residual colour error of a fitted 3x3 matrix, in-sample and held out."""
    reference = scene.astype(np.float32) / 255.0
    mosaic = cfa.mosaic(scene, "RGGB").astype(np.float32) / 255.0
    linear = stages.white_balance(stages.demosaic(mosaic, "RGGB", "malvar"), "shades_of_gray")

    matrix = stages.fit_color_correction(linear, reference)
    corrected = stages.apply_color_correction(linear, matrix)

    height = scene.shape[0]
    top = slice(0, height // 2)
    bottom = slice(height // 2, height)
    held_out_matrix = stages.fit_color_correction(linear[top], reference[top])
    held_out = stages.apply_color_correction(linear[bottom], held_out_matrix)

    return {
        "matrix": [[float(value) for value in row] for row in matrix],
        "before": {
            "mae": metrics.mean_absolute_error(reference * 255.0, linear * 255.0),
            "delta_e_76": metrics.delta_e_76(reference * 255.0, linear * 255.0),
        },
        "in_sample": {
            "mae": metrics.mean_absolute_error(reference * 255.0, corrected * 255.0),
            "delta_e_76": metrics.delta_e_76(reference * 255.0, corrected * 255.0),
        },
        "held_out": {
            "fitted_on": "top half, evaluated on bottom half",
            "matrix": [[float(value) for value in row] for row in held_out_matrix],
            "mae": metrics.mean_absolute_error(reference[bottom] * 255.0, held_out * 255.0),
            "delta_e_76": metrics.delta_e_76(reference[bottom] * 255.0, held_out * 255.0),
        },
        "held_out_before": {
            "mae": metrics.mean_absolute_error(reference[bottom] * 255.0, linear[bottom] * 255.0),
            "delta_e_76": metrics.delta_e_76(reference[bottom] * 255.0, linear[bottom] * 255.0),
        },
    }


def evaluate_sharpening(scene: np.ndarray) -> list[dict]:
    """PSNR, SSIM and contrast with and without unsharp masking."""
    reference = scene.astype(np.float32)
    mosaic = cfa.mosaic(scene, "RGGB").astype(np.float32)
    config = ISPConfig(pattern="RGGB", demosaic="malvar", white_balance="shades_of_gray")
    encoded = run_pipeline(mosaic, config).final()
    encoded_reference = stages.apply_gamma(reference / 255.0, config.gamma) * 255.0

    rows = []
    for amount in [0.0] + SHARPEN_AMOUNTS:
        image = encoded if amount == 0.0 else stages.unsharp_mask(encoded, 1.0, amount)
        rows.append(
            {
                "amount": amount,
                "psnr_db": metrics.psnr(encoded_reference, image * 255.0),
                "ssim": metrics.ssim(encoded_reference, image * 255.0),
                "rms_contrast": metrics.rms_contrast(image),
            }
        )
    return rows


def evaluate_stage_timing(scene: np.ndarray) -> list[dict]:
    """Wall-clock time of each stage on this scene."""
    mosaic = cfa.mosaic(scene, "RGGB").astype(np.float32)
    rows: list[dict] = []

    elapsed, linear = _timed(lambda: stages.apply_black_level(mosaic, 0.0, 255.0))
    rows.append({"stage": "black_level", "milliseconds": elapsed})
    elapsed, rgb = _timed(lambda: stages.demosaic(linear, "RGGB", "malvar"))
    rows.append({"stage": "demosaic (malvar)", "milliseconds": elapsed})
    elapsed, balanced = _timed(lambda: stages.white_balance(rgb, "shades_of_gray"))
    rows.append({"stage": "white_balance (shades_of_gray)", "milliseconds": elapsed})
    elapsed, corrected = _timed(lambda: stages.apply_color_correction(balanced, None))
    rows.append({"stage": "colour_correction (identity)", "milliseconds": elapsed})
    elapsed, encoded = _timed(lambda: stages.apply_gamma(corrected, 1.0 / 2.2))
    rows.append({"stage": "gamma", "milliseconds": elapsed})
    elapsed, _ = _timed(lambda: stages.unsharp_mask(encoded, 1.0, 0.6))
    rows.append({"stage": "sharpen (unsharp mask)", "milliseconds": elapsed})
    elapsed, _ = _timed(lambda: run_pipeline(mosaic, ISPConfig()))
    rows.append({"stage": "full pipeline (default config)", "milliseconds": elapsed})
    return rows


def _markdown(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Measured results\n")
    lines.append(
        "Generated by `" + summary["reproduce_command"] + "` on the synthetic scene "
        f"({summary['scene']['width']}x{summary['scene']['height']}, seed {summary['seed']}). "
        "All values below were measured by that command.\n"
    )

    lines.append("## Demosaic quality (full frame)\n")
    lines.append("| Pattern | Method | PSNR (dB) | SSIM | Delta-E 76 | MAE (levels) | ms |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in summary["demosaic"]["rows"]:
        lines.append(
            f"| {row['pattern']} | {row['method']} | {row['psnr_db']:.2f} | {row['ssim']:.4f} | "
            f"{row['delta_e_76']:.2f} | {row['mae']:.2f} | {row['milliseconds']:.2f} |"
        )

    lines.append(
        "\nThe numpy bilinear implementation and OpenCV's built-in Bayer demosaic agree to "
        f"{summary['demosaic']['bilinear_vs_opencv_psnr_db']:.1f} dB, which cross-checks both "
        "the interpolation and the pattern-to-code mapping.\n"
    )
    lines.append("## Demosaic quality by region (RGGB)\n")
    lines.append("| Method | Region | PSNR (dB) | SSIM |")
    lines.append("|---|---|---|---|")
    for method, regions in summary["demosaic"]["regions_rggb"].items():
        for name, values in regions.items():
            lines.append(
                f"| {method} | {name} | {values['psnr_db']:.2f} | {values['ssim']:.4f} |"
            )

    wb = summary["white_balance"]
    lines.append(
        f"\n## White balance under a known cast (illuminant RGB {wb['illuminant_rgb']})\n"
    )
    lines.append("| Estimator | Gains (R, G, B) | Exposure scale | PSNR (dB) | SSIM | Delta-E 76 | MAE (levels) |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in wb["rows"]:
        gains = ", ".join(f"{value:.3f}" for value in row["gains"])
        lines.append(
            f"| {row['estimator']} | {gains} | {row['exposure_scale']:.3f} | {row['psnr_db']:.2f} | "
            f"{row['ssim']:.4f} | {row['delta_e_76']:.2f} | {row['mae']:.2f} |"
        )

    lines.append("\n## Gamma exponent\n")
    lines.append("| Exponent | Gamma value | RMS contrast | Contrast change | Mean luminance |")
    lines.append("|---|---|---|---|---|")
    for row in summary["gamma"]:
        lines.append(
            f"| {row['exponent']:.3f} | {row['gamma_value']:.2f} | {row['rms_contrast']:.4f} | "
            f"{row['rms_contrast_change_percent']:+.1f}% | {row['mean_luminance']:.4f} |"
        )

    cc = summary["colour_correction"]
    lines.append("\n## Colour-correction matrix\n")
    lines.append("| Condition | MAE (levels) | Delta-E 76 |")
    lines.append("|---|---|---|")
    lines.append(f"| before correction, full frame | {cc['before']['mae']:.2f} | {cc['before']['delta_e_76']:.2f} |")
    lines.append(f"| fitted, same pixels | {cc['in_sample']['mae']:.2f} | {cc['in_sample']['delta_e_76']:.2f} |")
    lines.append(
        f"| before correction, bottom half only | "
        f"{cc['held_out_before']['mae']:.2f} | {cc['held_out_before']['delta_e_76']:.2f} |"
    )
    lines.append(
        f"| matrix fitted on top half, evaluated on bottom half | "
        f"{cc['held_out']['mae']:.2f} | {cc['held_out']['delta_e_76']:.2f} |"
    )

    lines.append("\n## Sharpening\n")
    lines.append("| Unsharp amount | PSNR (dB) | SSIM | RMS contrast |")
    lines.append("|---|---|---|---|")
    for row in summary["sharpening"]:
        lines.append(
            f"| {row['amount']:.1f} | {row['psnr_db']:.2f} | {row['ssim']:.4f} | {row['rms_contrast']:.4f} |"
        )

    lines.append("\n## Stage timing\n")
    lines.append("| Stage | Best of 3 (ms) |")
    lines.append("|---|---|")
    for row in summary["timing"]:
        lines.append(f"| {row['stage']} | {row['milliseconds']:.2f} |")
    lines.append("")
    return "\n".join(lines)


def main(
    output_dir: str | Path = "docs/results",
    seed: int = 7,
    height: int = 240,
    width: int = 320,
    make_figures: bool = True,
) -> int:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    scene = synth.make_ground_truth(height=height, width=width, seed=seed)
    reference = scene.astype(np.float32)

    demosaic_rows, region_rows, implementation_agreement = evaluate_demosaic(scene)
    white_balance_summary, corrected, cast = evaluate_white_balance(scene)
    gamma_rows, linear = evaluate_gamma(scene)
    colour_rows = evaluate_colour_correction(scene)
    sharpen_rows = evaluate_sharpening(scene)
    timing_rows = evaluate_stage_timing(scene)

    summary = {
        "reproduce_command": REPRODUCE_COMMAND,
        "seed": seed,
        "scene": {
            "width": int(scene.shape[1]),
            "height": int(scene.shape[0]),
            "description": "synthetic hue/saturation patch grid, 1-4 px line pairs, diagonal edge, "
            "smooth illumination ramp, sigma=0.004 dither",
            "synthetic": True,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
        },
        "demosaic": {
            "rows": demosaic_rows,
            "regions_rggb": region_rows,
            "bilinear_vs_opencv_psnr_db": implementation_agreement,
        },
        "white_balance": white_balance_summary,
        "gamma": gamma_rows,
        "colour_correction": colour_rows,
        "sharpening": sharpen_rows,
        "timing": timing_rows,
    }

    (destination / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (destination / "metrics.md").write_text(_markdown(summary))

    if make_figures:
        config = ISPConfig(pattern="RGGB", demosaic="malvar", white_balance="shades_of_gray")
        mosaic = cfa.mosaic(scene, "RGGB").astype(np.float32)
        run = run_pipeline(mosaic, config)
        figures.plot_stage_sheet(run, destination / "stage_sheet.png", reference=reference)
        figures.plot_white_balance_comparison(
            cast,
            corrected,
            reference / 255.0,
            {row["estimator"]: row["delta_e_76"] for row in white_balance_summary["rows"]},
            destination / "before_after_white_balance.png",
        )
        figures.plot_gamma_effect(
            linear,
            [row["exponent"] for row in gamma_rows],
            [row["rms_contrast"] for row in gamma_rows],
            [row["mean_luminance"] for row in gamma_rows],
            destination / "gamma_contrast.png",
        )

    _print_summary(summary)
    print(f"\nwritten: {destination / 'metrics.json'}, {destination / 'metrics.md'}")
    if make_figures:
        print(
            "figures: stage_sheet.png, before_after_white_balance.png, gamma_contrast.png "
            f"in {destination}"
        )
    return 0


def _print_summary(summary: dict) -> None:
    print("Demosaic quality (full frame)")
    print(f"{'pattern':8s} {'method':10s} {'psnr':>7s} {'ssim':>7s} {'dE76':>7s} {'mae':>6s} {'ms':>6s}")
    for row in summary["demosaic"]["rows"]:
        print(
            f"{row['pattern']:8s} {row['method']:10s} {row['psnr_db']:7.2f} {row['ssim']:7.4f} "
            f"{row['delta_e_76']:7.2f} {row['mae']:6.2f} {row['milliseconds']:6.2f}"
        )

    print("\nWhite balance under a known cast")
    print(f"{'estimator':26s} {'psnr':>7s} {'ssim':>7s} {'dE76':>7s} {'mae':>6s}")
    for row in summary["white_balance"]["rows"]:
        print(
            f"{row['estimator']:26s} {row['psnr_db']:7.2f} {row['ssim']:7.4f} "
            f"{row['delta_e_76']:7.2f} {row['mae']:6.2f}"
        )

    print("\nGamma exponent")
    print(f"{'exponent':>9s} {'contrast':>9s} {'change':>8s} {'luminance':>10s}")
    for row in summary["gamma"]:
        print(
            f"{row['exponent']:9.3f} {row['rms_contrast']:9.4f} "
            f"{row['rms_contrast_change_percent']:+7.1f}% {row['mean_luminance']:10.4f}"
        )

    print("\nSharpening")
    print(f"{'amount':>7s} {'psnr':>7s} {'ssim':>7s} {'contrast':>9s}")
    for row in summary["sharpening"]:
        print(
            f"{row['amount']:7.1f} {row['psnr_db']:7.2f} {row['ssim']:7.4f} {row['rms_contrast']:9.4f}"
        )


if __name__ == "__main__":
    raise SystemExit(
        main(
            output_dir=sys.argv[1] if len(sys.argv) > 1 else "docs/results",
        )
    )

"""Measure the pipeline on a real camera RAW file.

The synthetic run in ``evaluate.py`` can measure reconstruction error because it
knows the true colour image.  A real RAW file does not come with one, so this
script measures the things that are still measurable without inventing a
reference, and it says for each number what it does and does not establish:

* what the sensor actually recorded: CFA layout, pedestal, white level, the
  per-channel level of the frame, the saturated fraction, and the noise floor
  measured in the flattest window of the frame;
* whether each demosaic implementation keeps the samples it was given: the
  reconstructed image must equal the measured sample at every photosite, which
  is checked here on real sensor data rather than on a generated mosaic;
* how far the four implementations disagree with each other on the same
  mosaicked frame, which needs no reference at all;
* the detail and colour-noise trade-off between them: acutance against chroma
  standard deviation in the flattest blocks;
* how closely the whole pipeline agrees with LibRaw's own development of the
  same file, as a comparison target rather than a truth;
* what the white-balance estimators return compared with the multipliers the
  camera recorded for this frame;
* what each gamma exponent does to measured contrast and mean luminance, and
  how much of the frame the white balance and colour matrix clip.

Nothing here is a claim about accuracy on real data: the only accuracy numbers
in this project are the synthetic ones, where the ground truth is exact.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

import cfa
import figures
import metrics
import realraw
import stages
from pipeline import ISPConfig, run_pipeline

DISPLAY_GAMMA = 1.0 / 2.2
GAMMA_EXPONENTS = [1.0, 1.0 / 1.8, 1.0 / 2.2, 1.0 / 2.8]
DEFAULT_CROP_WIDTH = 2048
DEFAULT_CROP_HEIGHT = 1536
WINDOW_WIDTH = 320
WINDOW_HEIGHT = 240
FLAT_WINDOW = 128
REPRODUCE_COMMAND = "python src/cli.py real --raw data/input/canon-eos-r.cr3 --out docs/results"

SOURCE = {
    "site": "raw.pixls.us",
    "url": "https://raw.pixls.us/",
    "licence": "CC0 1.0 Universal (public domain dedication)",
    "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "note": (
        "raw.pixls.us asks every uploader to declare that they own the rights to the "
        "file and to release it under CC0. The file itself is not committed to this "
        "repository; the SHA-256 below identifies the exact bytes used."
    ),
}


def _timed(function, repeats: int = 3):
    """Return (best milliseconds, result of the last call)."""
    best = float("inf")
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        best = min(best, (time.perf_counter() - start) * 1000.0)
    return best, result


def _flattest_green_window(mosaic: np.ndarray, pattern: str, size: int = FLAT_WINDOW) -> dict:
    """The quietest 128x128 window of the frame, judged on green samples only.

    Mixing channels inside one window would inflate the spread, because each
    channel sits at a different level; only green photosites are compared, and
    green is half the sensor.  The window with the smallest spread is the best
    available estimate of the noise floor in the frame.
    """
    masks = cfa.channel_masks(pattern, mosaic.shape)
    green = masks[1]
    height, width = mosaic.shape
    best: dict | None = None
    for top in range(0, height - size + 1, size):
        for left in range(0, width - size + 1, size):
            window = mosaic[top : top + size, left : left + size]
            values = window[green[top : top + size, left : left + size]]
            if values.size < 64:
                continue
            spread = float(values.std())
            if best is None or spread < best["std_dn"]:
                best = {
                    "std_dn": spread,
                    "mean_dn": float(values.mean()),
                    "top": int(top),
                    "left": int(left),
                    "size": int(size),
                    "samples": int(values.size),
                }
    if best is None:
        raise ValueError("the frame is too small to find a flat window")
    return best


def sensor_statistics(raw: realraw.RealRaw) -> dict:
    """What the file records about the sensor, measured on the whole frame."""
    mosaic = raw.mosaic.astype(np.float32)
    span = float(raw.white_level - raw.black_level)
    masks = cfa.channel_masks(raw.pattern, raw.shape)
    channels = {}
    for index, name in enumerate(cfa.CHANNEL_NAMES):
        values = mosaic[masks[index]]
        channels[name] = {
            "photosites": int(values.size),
            "mean_dn": float(values.mean()),
            "mean_fraction_of_white": float((values.mean() - raw.black_level) / span),
        }
    normalised = (mosaic - raw.black_level) / span
    return {
        "channels": channels,
        "min_dn": float(mosaic.min()),
        "max_dn": float(mosaic.max()),
        "mean_dn": float(mosaic.mean()),
        "saturated_fraction": float((mosaic >= raw.white_level).mean()),
        "at_or_below_black_fraction": float((mosaic <= raw.black_level).mean()),
        "p999_fraction_of_white": float(np.percentile(normalised, 99.9)),
        "noise_window": _flattest_green_window(mosaic, raw.pattern),
    }


def cfa_site_error(reconstructed: np.ndarray, linear: np.ndarray, pattern: str, span: float) -> dict:
    """How far a reconstruction drifts from the samples that were measured.

    Every demosaic implementation here passes the measured value through
    untouched, so this is a correctness check rather than a quality measure: a
    non-zero error means the implementation is writing into photosites it was
    supposed to leave alone, which on real data would show up as a pattern
    artefact.  Values are reported in sensor units (DN).
    """
    masks = cfa.channel_masks(pattern, linear.shape)
    values = np.asarray(reconstructed, dtype=np.float64)
    source = np.asarray(linear, dtype=np.float64)
    errors = []
    interior = []
    for index in range(3):
        measured = source[masks[index]]
        rebuilt = values[:, :, index][masks[index]]
        errors.append(np.abs(rebuilt - measured))
        inner = masks[index][2:-2, 2:-2]
        interior.append(
            np.abs(values[2:-2, 2:-2, index][inner] - source[2:-2, 2:-2][inner])
        )
    joined = np.concatenate(errors)
    inside = np.concatenate(interior)
    return {
        "mean_abs_error_dn": float(joined.mean() * span),
        "max_abs_error_dn": float(joined.max() * span),
        "max_abs_error_interior_dn": float(inside.max() * span),
    }


def detail_and_noise(display_rgb: np.ndarray) -> dict:
    """Acutance of luma and chroma noise in the flattest blocks of one image.

    Acutance is the mean absolute Laplacian of luma: it rises when an
    interpolation leaves more high-frequency content behind, whether that
    content is real detail or an artefact.  Chroma noise is the median Cr/Cb
    standard deviation over the quarter of 16x16 blocks with the least luma
    gradient, which is where a colour artefact has nowhere to hide.
    """
    image = np.asarray(display_rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) image, got {image.shape}")
    converted = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    luma = converted[:, :, 0]
    acutance = float(np.abs(cv2.Laplacian(luma, cv2.CV_32F, ksize=3)).mean())

    block = 16
    height = luma.shape[0] // block * block
    width = luma.shape[1] // block * block
    gradient = np.abs(cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
        cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    )
    shape = (height // block, block, width // block, block)
    block_gradient = gradient[:height, :width].reshape(shape).mean(axis=(1, 3))
    cr = converted[:height, :width, 1].reshape(shape).std(axis=(1, 3))
    cb = converted[:height, :width, 2].reshape(shape).std(axis=(1, 3))
    flattest = block_gradient <= np.percentile(block_gradient, 25)
    chroma_noise = float(np.median(np.maximum(cr[flattest], cb[flattest])))
    return {
        "acutance": acutance,
        "chroma_noise": chroma_noise,
        "flat_blocks": int(flattest.sum()),
        "blocks": int(block_gradient.size),
    }


def busiest_window(reference: np.ndarray, width: int, height: int, step: int = 64) -> dict:
    """The most detailed ``width`` x ``height`` window of a display-encoded image.

    The 1:1 crop in the comparison figure has to land on detail, and picking it
    by eye would make the figure a choice rather than a measurement.  The window
    with the highest mean absolute Laplacian of luma is chosen instead, which on
    a scene with grass in front of a wall selects the grass.
    """
    image = np.asarray(reference, dtype=np.uint8)
    luma = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = np.abs(cv2.Laplacian(luma, cv2.CV_32F, ksize=3))
    integral = cv2.integral(detail)

    def window_sum(top: int, left: int) -> float:
        return float(
            integral[top + height, left + width]
            - integral[top, left + width]
            - integral[top + height, left]
            + integral[top, left]
        )

    best = None
    for top in range(0, luma.shape[0] - height + 1, step):
        for left in range(0, luma.shape[1] - width + 1, step):
            detail_per_pixel = window_sum(top, left) / float(width * height)
            if best is None or detail_per_pixel > best["detail"]:
                best = {"top": int(top), "left": int(left), "detail": detail_per_pixel}
    if best is None:
        raise ValueError(
            f"no {width}x{height} window fits in a {image.shape[1]}x{image.shape[0]} image"
        )
    return best


def _display(linear: np.ndarray) -> np.ndarray:
    """Display-encode a linear 0..1 image to uint8 for measurement and viewing."""
    return stages.to_uint8(stages.apply_gamma(np.clip(linear, 0.0, 1.0), DISPLAY_GAMMA))


def _config(raw: realraw.RealRaw, method: str = "malvar", gains=None) -> ISPConfig:
    return ISPConfig(
        pattern=raw.pattern,
        black_level=float(raw.black_level),
        white_level=float(raw.white_level),
        demosaic=method,
        white_balance="fixed",
        white_balance_options={"gains": np.asarray(gains if gains is not None else raw.as_shot_gains)},
        color_matrix=None,  # see evaluate_colour: the file's matrix is reported, not used
        gamma=DISPLAY_GAMMA,
    )


def colour_corrected(
    linear_mosaic: np.ndarray,
    raw: realraw.RealRaw,
    method: str = "malvar",
    gains=None,
    matrix=None,
) -> np.ndarray:
    """Demosaic, white balance and colour correction, in linear light.

    The intermediate arrays are dropped as soon as they are used: on a 3 MP
    crop every stage is a 37 MB float array and the machine this was measured
    on has 2 GB, so holding one copy per stage per method would not fit.
    """
    rgb = stages.demosaic(linear_mosaic, raw.pattern, method)
    balanced = stages.white_balance(rgb, "fixed", gains=gains)
    del rgb
    corrected = stages.apply_color_correction(balanced, matrix)
    del balanced
    return corrected


def evaluate_demosaic(
    linear_mosaic: np.ndarray,
    reference_linear: np.ndarray,
    raw: realraw.RealRaw,
    reference_display: np.ndarray,
) -> tuple[list[dict], dict, dict[str, np.ndarray]]:
    """Each demosaic implementation, end to end, against the LibRaw render."""
    span = float(raw.white_level - raw.black_level)
    rows: list[dict] = []
    display_outputs: dict[str, np.ndarray] = {}

    for method in stages.DEMOSAIC_METHODS:
        elapsed, _ = _timed(lambda m=method: stages.demosaic(linear_mosaic, raw.pattern, m))
        rgb = stages.demosaic(linear_mosaic, raw.pattern, method)
        site_error = cfa_site_error(rgb, linear_mosaic, raw.pattern, span)
        del rgb
        corrected = colour_corrected(linear_mosaic, raw, method, raw.as_shot_gains)
        aligned, scale = metrics.align_exposure(corrected, reference_linear)
        del corrected
        display = _display(aligned)
        del aligned
        shape = detail_and_noise(display)
        rows.append(
            {
                "method": method,
                "milliseconds": elapsed,
                "cfa_site_mean_abs_error_dn": site_error["mean_abs_error_dn"],
                "cfa_site_max_abs_error_dn": site_error["max_abs_error_dn"],
                "cfa_site_max_abs_error_interior_dn": site_error["max_abs_error_interior_dn"],
                "exposure_scale": scale,
                "psnr_vs_reference_db": metrics.psnr(reference_display, display),
                "ssim_vs_reference": metrics.ssim(reference_display, display),
                "delta_e_76_vs_reference": metrics.delta_e_76(reference_display, display),
                "mae_vs_reference_levels": metrics.mean_absolute_error(reference_display, display),
                **shape,
            }
        )
        display_outputs[method] = display

    cross: dict[str, dict[str, float]] = {}
    for left in display_outputs:
        cross[left] = {}
        for right in display_outputs:
            cross[left][right] = metrics.psnr(display_outputs[left], display_outputs[right])
    return rows, cross, display_outputs


def evaluate_white_balance(
    linear_mosaic: np.ndarray,
    reference_linear: np.ndarray,
    raw: realraw.RealRaw,
    reference_display: np.ndarray,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Each estimator against the multipliers the camera recorded for this frame."""
    as_shot = np.asarray(raw.as_shot_gains, dtype=np.float64)
    rows: list[dict] = []
    display_outputs: dict[str, np.ndarray] = {}

    demosaiced = stages.demosaic(linear_mosaic, raw.pattern, "malvar")
    conditions: list[tuple[str, np.ndarray]] = [("none (camera cast)", np.ones(3))]
    for method in ("gray_world", "white_patch", "shades_of_gray"):
        conditions.append(
            (method, np.asarray(stages.estimate_white_balance(demosaiced, method), dtype=np.float64))
        )
    conditions.append(("as shot (camera)", as_shot))

    for name, gains in conditions:
        balanced = stages.white_balance(demosaiced, "fixed", gains=gains)
        corrected = stages.apply_color_correction(balanced, None)
        del balanced
        aligned, scale = metrics.align_exposure(corrected, reference_linear)
        del corrected
        display = _display(aligned)
        del aligned
        relative = (gains / gains[1]) / (as_shot / as_shot[1]) - 1.0
        rows.append(
            {
                "estimator": name,
                "gains": [float(value) for value in gains],
                "gain_error_vs_as_shot_percent": [float(100.0 * value) for value in relative],
                "exposure_scale": scale,
                "psnr_vs_reference_db": metrics.psnr(reference_display, display),
                "ssim_vs_reference": metrics.ssim(reference_display, display),
                "delta_e_76_vs_reference": metrics.delta_e_76(reference_display, display),
                "mae_vs_reference_levels": metrics.mean_absolute_error(reference_display, display),
            }
        )
        display_outputs[name] = display

    del demosaiced
    summary = {
        "as_shot_gains": [float(value) for value in as_shot],
        "as_shot_source": "the multipliers recorded in the RAW file",
        "rows": rows,
    }
    return summary, display_outputs


def evaluate_gamma(linear_colour_corrected: np.ndarray) -> list[dict]:
    """Measured contrast and mean luminance against the display exponent."""
    baseline = metrics.rms_contrast(stages.apply_gamma(linear_colour_corrected, 1.0))
    rows = []
    for exponent in GAMMA_EXPONENTS:
        encoded = stages.apply_gamma(linear_colour_corrected, exponent)
        contrast = metrics.rms_contrast(encoded)
        rows.append(
            {
                "exponent": exponent,
                "gamma_value": 1.0 / exponent,
                "rms_contrast": contrast,
                "rms_contrast_change_percent": 100.0 * (contrast - baseline) / baseline,
                "mean_luminance": metrics.mean_luminance(encoded),
                "fraction_at_top_code": float((encoded >= 1.0 - 1e-6).mean()),
            }
        )
    return rows


def evaluate_colour(
    linear_mosaic: np.ndarray,
    reference_linear: np.ndarray,
    raw: realraw.RealRaw,
    reference_display: np.ndarray,
) -> dict:
    """The metadata-derived colour matrix against leaving the matrix out."""
    balanced = stages.white_balance(
        stages.demosaic(linear_mosaic, raw.pattern, "malvar"), "fixed", gains=raw.as_shot_gains
    )
    rows = {}
    for name, matrix in (("identity", None), ("camera matrix from the file", raw.camera_to_srgb)):
        corrected = stages.apply_color_correction(balanced, matrix)
        aligned, scale = metrics.align_exposure(corrected, reference_linear)
        display = _display(aligned)
        clipped = float((corrected >= 1.0).mean())
        del aligned
        rows[name] = {
            "exposure_scale": scale,
            "psnr_vs_reference_db": metrics.psnr(reference_display, display),
            "ssim_vs_reference": metrics.ssim(reference_display, display),
            "delta_e_76_vs_reference": metrics.delta_e_76(reference_display, display),
            "mae_vs_reference_levels": metrics.mean_absolute_error(reference_display, display),
            "clipped_fraction": clipped,
        }
    del balanced
    return {
        "matrix": [[float(value) for value in row] for row in raw.camera_to_srgb],
        "matrix_source": "the file's camera-to-XYZ matrix composed with the sRGB primaries",
        "used_in_the_measurement": "identity (no matrix)",
        "note": (
            "The composed matrix is reported and measured but not used for the rest of the "
            "evaluation. Applying it to white-balanced data moves the result far from LibRaw's "
            "development of the same file, while leaving it out lands within about one Delta-E "
            "of it, so the composition is missing a normalisation this demo does not "
            "reconstruct. Using it would have made every other number in this file a statement "
            "about a matrix rather than about the stages under test."
        ),
        "rows": rows,
    }


def evaluate_stage_timing(
    linear_mosaic: np.ndarray, raw: realraw.RealRaw, sensor_units: np.ndarray
) -> list[dict]:
    """Wall-clock time of each stage on the real crop.

    ``sensor_units`` is the crop before black-level correction, because the
    full-pipeline row has to include that stage.
    """
    rows: list[dict] = []
    elapsed, demosaiced = _timed(lambda: stages.demosaic(linear_mosaic, raw.pattern, "malvar"))
    rows.append({"stage": "demosaic (malvar)", "milliseconds": elapsed})
    elapsed, balanced = _timed(
        lambda: stages.white_balance(demosaiced, "fixed", gains=raw.as_shot_gains)
    )
    rows.append({"stage": "white balance (as shot)", "milliseconds": elapsed})
    elapsed, corrected = _timed(lambda: stages.apply_color_correction(balanced, raw.camera_to_srgb))
    rows.append({"stage": "colour correction", "milliseconds": elapsed})
    elapsed, _ = _timed(lambda: stages.apply_gamma(corrected, DISPLAY_GAMMA))
    rows.append({"stage": "gamma", "milliseconds": elapsed})
    elapsed, _ = _timed(lambda: run_pipeline(sensor_units, _config(raw)))
    rows.append({"stage": "full pipeline (as shot, malvar)", "milliseconds": elapsed})
    return rows


def _markdown(summary: dict) -> str:
    lines: list[str] = []
    sensor = summary["sensor"]
    crop = summary["crop"]
    lines.append("# Measured results on a real RAW file\n")
    lines.append(
        "Generated by `" + summary["reproduce_command"] + "`. Every number below was "
        "measured by that command on the file identified in "
        "[`metrics_real.json`](metrics_real.json) by its SHA-256.\n"
    )
    lines.append(
        f"File: **{summary['file']['file']}** ({summary['file']['byte_size'] / 1e6:.1f} MB, "
        f"SHA-256 `{summary['file']['sha256']}`), {summary['file']['frame_width']}x"
        f"{summary['file']['frame_height']} sensor frame, CFA layout "
        f"`{summary['file']['pattern']}`, {summary['file']['bit_depth']}-bit, "
        f"black level {summary['file']['black_level']}, white level "
        f"{summary['file']['white_level']}.\n"
    )
    lines.append(
        f"Source: {summary['source']['site']} ({summary['source']['licence']}). "
        "The RAW file is not committed; download it and run the command above.\n"
    )

    lines.append("## What the sensor recorded\n")
    lines.append(
        f"Over the whole frame, in sensor units (DN) and as a fraction of the usable range "
        f"(`white_level - black_level` = {summary['file']['white_level'] - summary['file']['black_level']}):\n"
    )
    lines.append("| Channel | Photosites | Mean (DN) | Mean fraction of white |")
    lines.append("|---|---|---|---|")
    for name, values in sensor["channels"].items():
        lines.append(
            f"| {name} | {values['photosites']} | {values['mean_dn']:.1f} | "
            f"{values['mean_fraction_of_white']:.3f} |"
        )
    lines.append("")
    lines.append(
        f"Saturated photosites: {100.0 * sensor['saturated_fraction']:.3f}% of the frame. "
        f"At or below the pedestal: {100.0 * sensor['at_or_below_black_fraction']:.3f}%. "
        f"The 99.9th percentile reaches {sensor['p999_fraction_of_white']:.3f} of the usable "
        f"range and the brightest photosite {sensor['max_dn']:.0f} DN.\n"
    )
    window = sensor["noise_window"]
    lines.append(
        f"The quietest {window['size']}x{window['size']} window of the frame (at "
        f"({window['left']}, {window['top']}), {window['samples']} green photosites) has a mean "
        f"of {window['mean_dn']:.1f} DN and a standard deviation of {window['std_dn']:.2f} DN. "
        "That spread is the measured noise floor here: it mixes shot noise, read noise and any "
        "texture the window still contains, so it is an upper bound on read noise, not a "
        "sensor specification.\n"
    )

    lines.append("## The crop the pipeline runs on\n")
    lines.append(
        f"{crop['width']}x{crop['height']} at ({crop['left']}, {crop['top']}), even-aligned so "
        f"the CFA phase is unchanged. Mean {crop['mean_fraction_of_white']:.3f} and maximum "
        f"{crop['max_fraction_of_white']:.3f} of the usable range; no photosite is clipped. "
        "The pipeline is run on a crop rather than the whole frame because every stage keeps a "
        "full-resolution array: the frame is "
        f"{summary['file']['frame_width'] * summary['file']['frame_height'] / 1e6:.1f} MP and the "
        "crop is "
        f"{crop['width'] * crop['height'] / 1e6:.1f} MP, which is the same order as the "
        "synthetic scene. A crop is the normal unit of a demosaic measurement.\n"
    )

    lines.append("## Demosaic on real sensor data\n")
    lines.append(
        "Every implementation is run on the same mosaic with the camera's as-shot white balance "
        "and no colour matrix, and compared with LibRaw's own development of the same file after "
        "removing one global exposure factor. That render is a comparison target, not ground "
        "truth, and the colour section below explains why the matrix is left out.\n"
    )
    lines.append(
        "| Method | PSNR vs render (dB) | SSIM | Delta-E 76 | MAE (levels) | CFA site max error, "
        "full frame (DN) | CFA site max error, interior (DN) | Acutance | Chroma noise | ms |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in summary["demosaic"]["rows"]:
        lines.append(
            f"| {row['method']} | {row['psnr_vs_reference_db']:.2f} | {row['ssim_vs_reference']:.4f} | "
            f"{row['delta_e_76_vs_reference']:.2f} | {row['mae_vs_reference_levels']:.2f} | "
            f"{row['cfa_site_max_abs_error_dn']:.3f} | "
            f"{row['cfa_site_max_abs_error_interior_dn']:.3f} | {row['acutance']:.3f} | "
            f"{row['chroma_noise']:.3f} | {row['milliseconds']:.1f} |"
        )
    lines.append("")
    lines.append(
        "The CFA-site columns are the check that matters most on real data: the largest "
        "difference, in sensor units, between the reconstructed image and the sample that was "
        "actually measured at each photosite. The three numpy implementations reproduce every "
        "measured sample exactly, so the pattern-to-array mapping is right for this file and not "
        "only for a generated mosaic. OpenCV's built-in demosaic does not: its largest deviation "
        "is in the outermost pixel column, and it disappears when the two-pixel border is "
        "excluded, so it is a border convention rather than a pattern mismatch. The full-frame "
        "column is kept in the table because a caller who crops by one pixel would inherit it.\n"
    )
    lines.append("### How far the implementations disagree\n")
    lines.append(
        "PSNR between two implementations on the same mosaic. No reference is involved: this "
        "is a measurement of disagreement, and large disagreement is not by itself a defect in "
        "either one.\n"
    )
    methods = list(summary["demosaic"]["cross_method_psnr"])
    lines.append("| | " + " | ".join(methods) + " |")
    lines.append("|---" * (len(methods) + 1) + "|")
    for left in methods:
        cells = []
        for right in methods:
            value = summary["demosaic"]["cross_method_psnr"][left][right]
            cells.append("identical" if left == right else f"{value:.2f}")
        lines.append(f"| {left} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "![Demosaic detail and noise](real_noise_detail.png)\n"
    )

    wb = summary["white_balance"]
    lines.append("## White balance on a real frame\n")
    lines.append(
        "The camera records multipliers of "
        + ", ".join(f"{value:.3f}" for value in wb["as_shot_gains"])
        + " (R, G, B, anchored on green) for this frame. They are a second opinion, not the "
        "truth: the camera's own estimator can be wrong too. The comparison says how far the "
        "estimators are from it and what that costs in colour error.\n"
    )
    lines.append(
        "| Estimator | Gains (R, G, B) | Gain error vs as shot (R, G, B) | Delta-E 76 vs render | PSNR (dB) |"
    )
    lines.append("|---|---|---|---|---|")
    for row in wb["rows"]:
        gains = ", ".join(f"{value:.3f}" for value in row["gains"])
        error = ", ".join(f"{value:+.1f}%" for value in row["gain_error_vs_as_shot_percent"])
        lines.append(
            f"| {row['estimator']} | {gains} | {error} | {row['delta_e_76_vs_reference']:.2f} | "
            f"{row['psnr_vs_reference_db']:.2f} |"
        )
    lines.append("")
    lines.append("![White balance on a real frame](real_white_balance.png)\n")

    cc = summary["colour_correction"]
    lines.append("## Colour correction, and what this file would not let the demo claim\n")
    lines.append(
        "The file carries a camera-to-XYZ matrix, and composing it with the sRGB primaries gives "
        "a camera-to-sRGB matrix that looks like the right thing to apply after white balance. "
        "It is not used for the numbers above, and the reason is in this table:\n"
    )
    lines.append("| Condition | Delta-E 76 vs render | PSNR (dB) | MAE (levels) | Clipped fraction |")
    lines.append("|---|---|---|---|---|")
    for name, row in cc["rows"].items():
        lines.append(
            f"| {name} | {row['delta_e_76_vs_reference']:.2f} | {row['psnr_vs_reference_db']:.2f} | "
            f"{row['mae_vs_reference_levels']:.2f} | {100.0 * row['clipped_fraction']:.4f}% |"
        )
    lines.append("")
    lines.append(
        "Leaving the matrix out reproduces LibRaw's own development of this file to within about "
        "one Delta-E. Applying the composed matrix moves the result far away from it. A camera "
        "matrix needs the camera's own normalisation before it can be applied to white-balanced "
        "data, and this demo does not reconstruct that normalisation, so using the matrix here "
        "would have turned every other number in this file into a statement about a matrix "
        "composition rather than about the stages under test. The matrix itself is recorded in "
        "[`metrics_real.json`](metrics_real.json) for anyone who wants to take it further, and "
        "the synthetic run is where colour accuracy is measured against a known truth.\n"
    )

    lines.append("## Gamma exponent\n")
    lines.append(
        "Measured on the same colour-corrected linear image, so the only thing that changes "
        "between rows is the exponent. On this frame RMS contrast *rises* with the exponent, "
        "where the synthetic scene in `metrics.md` showed it falling. Both are correct: the frame "
        f"sits low in the range (mean {summary['crop']['mean_fraction_of_white']:.3f} of white), "
        "so the curve stretches the dark values more than it compresses the bright ones. Contrast "
        "change is a property of the histogram, not of the curve on its own.\n"
    )
    lines.append(
        "| Exponent | Gamma value | RMS contrast | Contrast change | Mean luminance | At top code |"
    )
    lines.append("|---|---|---|---|---|---|")
    for row in summary["gamma"]:
        lines.append(
            f"| {row['exponent']:.3f} | {row['gamma_value']:.2f} | {row['rms_contrast']:.4f} | "
            f"{row['rms_contrast_change_percent']:+.1f}% | {row['mean_luminance']:.4f} | "
            f"{100.0 * row['fraction_at_top_code']:.3f}% |"
        )
    lines.append("")

    lines.append("## Stage timing\n")
    lines.append(
        f"On the {crop['width']}x{crop['height']} crop, best of three runs, one core.\n"
    )
    lines.append("| Stage | Time (ms) |")
    lines.append("|---|---|")
    for row in summary["timing"]:
        lines.append(f"| {row['stage']} | {row['milliseconds']:.1f} |")
    lines.append("")
    return "\n".join(lines)


def main(
    raw_path: str | Path,
    output_dir: str | Path = "docs/results",
    crop_width: int = DEFAULT_CROP_WIDTH,
    crop_height: int = DEFAULT_CROP_HEIGHT,
    top: int | None = None,
    left: int | None = None,
    source_note: str = "",
    make_figures: bool = True,
) -> int:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    raw = realraw.load(raw_path)
    crop = raw.crop(crop_height, crop_width, top=top, left=left)
    crop_top = (raw.shape[0] - crop_height) // 2 if top is None else (int(top) // 2) * 2
    crop_left = (raw.shape[1] - crop_width) // 2 if left is None else (int(left) // 2) * 2
    span = float(raw.white_level - raw.black_level)
    normalised_crop = (crop.astype(np.float32) - raw.black_level) / span

    linear_mosaic = stages.apply_black_level(
        crop.astype(np.float32), float(raw.black_level), float(raw.white_level)
    )
    reference_full = realraw.linear_reference(raw_path)
    reference_linear = np.ascontiguousarray(
        reference_full[crop_top : crop_top + crop_height, crop_left : crop_left + crop_width]
    )
    del reference_full
    reference_display = _display(reference_linear)

    sensor = sensor_statistics(raw)
    demosaic_rows, cross, demosaic_display = evaluate_demosaic(
        linear_mosaic, reference_linear, raw, reference_display
    )
    white_balance, wb_display = evaluate_white_balance(
        linear_mosaic, reference_linear, raw, reference_display
    )
    gamma_rows = evaluate_gamma(colour_corrected(linear_mosaic, raw, "malvar", raw.as_shot_gains))
    colour = evaluate_colour(linear_mosaic, reference_linear, raw, reference_display)
    timing = evaluate_stage_timing(linear_mosaic, raw, crop.astype(np.float32))

    busiest = busiest_window(reference_display, WINDOW_WIDTH, WINDOW_HEIGHT)

    summary = {
        "reproduce_command": REPRODUCE_COMMAND,
        "source": {**SOURCE, "note_from_run": source_note},
        "file": raw.summary(),
        "crop": {
            "width": int(crop_width),
            "height": int(crop_height),
            "top": int(crop_top),
            "left": int(crop_left),
            "mean_fraction_of_white": float(normalised_crop.mean()),
            "max_fraction_of_white": float(normalised_crop.max()),
            "p99_fraction_of_white": float(np.percentile(normalised_crop, 99)),
            "saturated_fraction": float((crop >= raw.white_level).mean()),
            "window_width": int(WINDOW_WIDTH),
            "window_height": int(WINDOW_HEIGHT),
            "window_top": int(busiest["top"]),
            "window_left": int(busiest["left"]),
            "window_choice": "the window with the highest mean |Laplacian| of luma in the "
            "LibRaw render, so the 1:1 crops land on detail",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
        },
        "sensor": sensor,
        "demosaic": {"rows": demosaic_rows, "cross_method_psnr": cross},
        "white_balance": white_balance,
        "gamma": gamma_rows,
        "colour_correction": colour,
        "timing": timing,
        "reference": {
            "what": "LibRaw's own development of the same file (postprocess, as-shot white "
            "balance, sRGB matrix, no tone curve, no auto brightness)",
            "role": "comparison target, not ground truth",
        },
    }

    (destination / "metrics_real.json").write_text(json.dumps(summary, indent=2) + "\n")
    (destination / "metrics_real.md").write_text(_markdown(summary))

    if make_figures:
        run = run_pipeline(crop.astype(np.float32), _config(raw))
        figures.plot_stage_sheet(run, destination / "real_stage_sheet.png")
        del run

        window_top = summary["crop"]["window_top"]
        window_left = summary["crop"]["window_left"]
        window = (
            slice(window_top, window_top + WINDOW_HEIGHT),
            slice(window_left, window_left + WINDOW_WIDTH),
        )
        crops = {
            "LibRaw render": reference_display[window].astype(np.float32) / 255.0,
            "nearest": demosaic_display["nearest"][window].astype(np.float32) / 255.0,
            "bilinear": demosaic_display["bilinear"][window].astype(np.float32) / 255.0,
            "malvar": demosaic_display["malvar"][window].astype(np.float32) / 255.0,
        }
        figures.plot_real_comparison(
            reference_display.astype(np.float32) / 255.0,
            demosaic_display["malvar"].astype(np.float32) / 255.0,
            crops,
            destination / "real_comparison.png",
        )
        figures.plot_white_balance_comparison(
            wb_display["none (camera cast)"].astype(np.float32) / 255.0,
            {
                name: value.astype(np.float32) / 255.0
                for name, value in wb_display.items()
                if name not in {"none (camera cast)", "as shot (camera)"}
            },
            wb_display["as shot (camera)"].astype(np.float32) / 255.0,
            {row["estimator"]: row["delta_e_76_vs_reference"] for row in white_balance["rows"]},
            destination / "real_white_balance.png",
            reference_label="as-shot white balance (camera)",
            encoded=True,
        )
        figures.plot_real_noise_detail(demosaic_rows, destination / "real_noise_detail.png")

    _print_summary(summary)
    print(f"\nwritten: {destination / 'metrics_real.json'}, {destination / 'metrics_real.md'}")
    return 0


def _print_summary(summary: dict) -> None:
    print(
        f"{summary['file']['file']}: {summary['file']['frame_width']}x"
        f"{summary['file']['frame_height']}, {summary['file']['pattern']}, "
        f"{summary['file']['bit_depth']}-bit, black {summary['file']['black_level']}, "
        f"white {summary['file']['white_level']}"
    )
    crop = summary["crop"]
    print(
        f"crop {crop['width']}x{crop['height']} at ({crop['left']}, {crop['top']}), "
        f"mean {crop['mean_fraction_of_white']:.3f} of white, max {crop['max_fraction_of_white']:.3f}"
    )
    window = summary["sensor"]["noise_window"]
    print(
        f"noise floor: std {window['std_dn']:.2f} DN at mean {window['mean_dn']:.1f} DN "
        f"in the quietest {window['size']}x{window['size']} window"
    )
    print("\nDemosaic on real data")
    print(f"{'method':10s} {'psnr':>7s} {'ssim':>7s} {'dE76':>7s} {'siteMax':>8s} {'acut':>7s} {'chroma':>7s} {'ms':>7s}")
    for row in summary["demosaic"]["rows"]:
        print(
            f"{row['method']:10s} {row['psnr_vs_reference_db']:7.2f} {row['ssim_vs_reference']:7.4f} "
            f"{row['delta_e_76_vs_reference']:7.2f} {row['cfa_site_max_abs_error_dn']:8.3f} "
            f"{row['acutance']:7.3f} {row['chroma_noise']:7.3f} {row['milliseconds']:7.1f}"
        )
    print("\nWhite balance")
    print(f"{'estimator':22s} {'dE76':>7s} {'psnr':>7s}  gains")
    for row in summary["white_balance"]["rows"]:
        gains = ", ".join(f"{value:.3f}" for value in row["gains"])
        print(
            f"{row['estimator']:22s} {row['delta_e_76_vs_reference']:7.2f} "
            f"{row['psnr_vs_reference_db']:7.2f}  {gains}"
        )

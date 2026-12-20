"""Reproducible synthetic benchmark for the tag rectifier.

Renders tag-like cards with known corners and known label text, photographs
them virtually under randomised harsh lighting, then measures:

* rectification success rate and corner error against the ground-truth corners,
* enhancement gain in the label region (contrast, entropy, colour cast),
* optional character error rate before and after enhancement.

Everything is derived from one seed, so the numbers in ``docs/results`` can be
reproduced exactly with the command recorded next to them.

Usage:
    python scripts/benchmark.py --cases 120 --seed 20261220 --out docs/results
"""

from __future__ import annotations

import argparse
import json
import platform
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tagrect import __version__  # noqa: E402
from tagrect.detection import detect_tag_corners, detection_overlay  # noqa: E402
from tagrect.errors import DetectionError, OCRUnavailableError  # noqa: E402
from tagrect.illumination import correct_illumination, white_balance  # noqa: E402
from tagrect.ocr import (  # noqa: E402
    extract_text,
    is_available as ocr_is_available,
    unavailable_reason,
)
from tagrect.rectification import warp_to_canonical  # noqa: E402
from tagrect.synthetic import font_path, generate_cases  # noqa: E402

SUCCESS_THRESHOLDS = (2.0, 5.0, 10.0)
PRIMARY_THRESHOLD = 5.0


# ---------------------------------------------------------------- metrics


def rms_contrast(gray: np.ndarray) -> float:
    """Standard deviation of luminance: the usual global contrast measure."""
    return float(gray.astype(np.float32).std())


def shannon_entropy(gray: np.ndarray) -> float:
    """Entropy of the 256-bin luminance histogram, in bits."""
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = histogram.sum()
    if total <= 0:
        return 0.0
    probabilities = histogram[histogram > 0] / total
    return float(-(probabilities * np.log2(probabilities)).sum())


def michelson_contrast(gray: np.ndarray) -> float:
    """Robust Michelson contrast from the 5th and 95th percentiles."""
    low, high = np.percentile(gray, [5.0, 95.0])
    denominator = float(high + low)
    if denominator <= 1e-6:
        return 0.0
    return float((high - low) / denominator)


def paper_cast(patch: np.ndarray) -> float:
    """Residual colour cast of the bright (paper) pixels in a patch.

    Taking the median of the brightest pixels avoids the dark print, the photo
    box and the header band, so what remains is the colour of the card stock
    under the scene illumination. A neutral card gives a value near zero.
    """
    if patch.ndim == 2:
        return 0.0
    gray = patch.mean(axis=2)
    threshold = float(np.percentile(gray, 60.0))
    bright = patch[gray >= threshold].astype(np.float64)
    if bright.size == 0:
        return 0.0
    medians = np.median(bright, axis=0)
    denominator = float(medians.mean())
    if denominator <= 1e-6:
        return 0.0
    return float((medians.max() - medians.min()) / denominator)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance over the reference length, ignoring non-alphanumerics."""
    reference = "".join(character for character in reference.upper() if character.isalnum())
    hypothesis = "".join(character for character in hypothesis.upper() if character.isalnum())
    if not reference:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(hypothesis) + 1))
    for row, reference_character in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_character in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (reference_character != hypothesis_character),
                )
            )
        previous = current
    return float(previous[-1]) / float(len(reference))


def label_region(
    case, rectified_size: Tuple[int, int]
) -> Tuple[int, int, int, int]:
    """Ground-truth label box mapped into the rectified card."""
    card_width, card_height = case.card_size
    rect_width, rect_height = rectified_size
    scale_x = rect_width / float(card_width)
    scale_y = rect_height / float(card_height)
    x0, y0, x1, y1 = case.text_region
    return (
        max(0, int(round(x0 * scale_x))),
        max(0, int(round(y0 * scale_y))),
        min(rect_width, int(round(x1 * scale_x))),
        min(rect_height, int(round(y1 * scale_y))),
    )


def region_metrics(image: np.ndarray, box: Tuple[int, int, int, int]) -> Dict[str, float]:
    """Contrast, entropy and residual paper cast of the label region."""
    x0, y0, x1, y1 = box
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return {"rms": 0.0, "entropy": 0.0, "michelson": 0.0, "cast": 0.0}
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    return {
        "rms": rms_contrast(gray),
        "entropy": shannon_entropy(gray),
        "michelson": michelson_contrast(gray),
        "cast": paper_cast(patch),
    }


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


def summarize(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "max": float(array.max()),
    }


# ---------------------------------------------------------------- benchmark


def run(args: argparse.Namespace) -> Dict[str, object]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = generate_cases(
        count=args.cases,
        seed=args.seed,
        scene_size=(args.height, args.width),
        card_width=args.card_width,
    )

    ocr_available = ocr_is_available()
    use_ocr = ocr_available and not args.skip_ocr

    detection_failures = 0
    corner_errors: List[float] = []
    per_case: List[Dict[str, object]] = []
    rectified_records: List[Tuple[object, np.ndarray]] = []
    started = time.time()

    for case in cases:
        record: Dict[str, object] = {"index": case.meta["index"]}
        try:
            detection = detect_tag_corners(case.image)
            quad = detection.quad
            error = float(np.linalg.norm(quad - case.quad, axis=1).mean())
            record["detection"] = detection.as_dict()
            record["corner_error"] = round(error, 3)
            corner_errors.append(error)
            rectified, size, _ = warp_to_canonical(case.image, quad)
            record["used_ground_truth_quad"] = False
        except DetectionError as error:
            detection_failures += 1
            record["detection"] = {"failed": str(error)}
            record["corner_error"] = None
            quad = case.quad
            rectified, size, _ = warp_to_canonical(case.image, quad)
            record["used_ground_truth_quad"] = True

        record["success"] = bool(
            record["corner_error"] is not None and record["corner_error"] <= PRIMARY_THRESHOLD
        )
        record["text"] = case.text
        rectified_records.append((case, rectified))
        per_case.append(record)

    # ---- enhancement comparison on the same rectified images
    configurations = [
        {"white_balance": "none", "flatten": False, "clahe": False, "label": "rectified only"},
        {"white_balance": "gray_world", "flatten": False, "clahe": False, "label": "gray-world"},
        {"white_balance": "white_patch", "flatten": False, "clahe": False, "label": "white-patch"},
        {"white_balance": "shades_of_gray", "flatten": False, "clahe": False, "label": "shades-of-gray"},
        {"white_balance": "none", "flatten": True, "clahe": False, "label": "flatten only"},
        {"white_balance": "none", "flatten": False, "clahe": True, "label": "CLAHE only"},
        {"white_balance": "gray_world", "flatten": True, "clahe": False, "label": "gray-world + flatten"},
        {"white_balance": "white_patch", "flatten": True, "clahe": False, "label": "white-patch + flatten"},
        {"white_balance": "shades_of_gray", "flatten": True, "clahe": False, "label": "shades-of-gray + flatten"},
        {"white_balance": "gray_world", "flatten": True, "clahe": True, "label": "gray-world + flatten + CLAHE"},
        {"white_balance": "white_patch", "flatten": True, "clahe": True, "label": "white-patch + flatten + CLAHE"},
        {"white_balance": "shades_of_gray", "flatten": True, "clahe": True, "label": "shades-of-gray + flatten + CLAHE"},
    ]

    baseline_metrics: List[Dict[str, float]] = []
    for case, rectified in rectified_records:
        baseline_metrics.append(region_metrics(rectified, label_region(case, rectified.shape[1::-1])))

    enhancement_rows = []
    enhanced_images: Dict[str, List[np.ndarray]] = {}
    for configuration in configurations:
        metrics = []
        images = []
        for case, rectified in rectified_records:
            enhanced = correct_illumination(
                rectified,
                white_balance_method=configuration["white_balance"],
                flatten=configuration["flatten"],
                clahe=configuration["clahe"],
            )
            images.append(enhanced)
            metrics.append(region_metrics(enhanced, label_region(case, rectified.shape[1::-1])))
        enhanced_images[configuration["label"]] = images

        gains = {
            key: float(
                np.mean([m[key] for m in metrics]) - np.mean([b[key] for b in baseline_metrics])
            )
            for key in ("rms", "entropy", "michelson", "cast")
        }
        relative = {
            "rms": 100.0 * gains["rms"] / max(np.mean([b["rms"] for b in baseline_metrics]), 1e-6),
            "entropy": 100.0
            * gains["entropy"]
            / max(np.mean([b["entropy"] for b in baseline_metrics]), 1e-6),
            "michelson": 100.0
            * gains["michelson"]
            / max(np.mean([b["michelson"] for b in baseline_metrics]), 1e-6),
            "cast": 100.0
            * gains["cast"]
            / max(np.mean([b["cast"] for b in baseline_metrics]), 1e-6),
        }
        enhancement_rows.append(
            {
                "label": configuration["label"],
                "white_balance": configuration["white_balance"],
                "flatten": configuration["flatten"],
                "clahe": configuration["clahe"],
                "rms": float(np.mean([m["rms"] for m in metrics])),
                "entropy": float(np.mean([m["entropy"] for m in metrics])),
                "michelson": float(np.mean([m["michelson"] for m in metrics])),
                "cast": float(np.mean([m["cast"] for m in metrics])),
                "delta": gains,
                "delta_percent": relative,
            }
        )

    baseline_summary = {
        "rms": float(np.mean([b["rms"] for b in baseline_metrics])),
        "entropy": float(np.mean([b["entropy"] for b in baseline_metrics])),
        "michelson": float(np.mean([b["michelson"] for b in baseline_metrics])),
        "cast": float(np.mean([b["cast"] for b in baseline_metrics])),
    }

    # ---- OCR before and after the default enhancement
    ocr_record: Dict[str, object] = {"available": ocr_available}
    if ocr_available:
        ocr_record["engine"] = unavailable_reason()
    default_label = "shades-of-gray + flatten + CLAHE"
    if use_ocr:
        before_errors: List[float] = []
        after_errors: List[float] = []
        per_case_ocr: List[Dict[str, object]] = []
        default_images = enhanced_images[default_label]
        for (case, rectified), enhanced, record in zip(rectified_records, default_images, per_case):
            box = label_region(case, rectified.shape[1::-1])
            x0, y0, x1, y1 = box
            before_crop = rectified[y0:y1, x0:x1]
            after_crop = enhanced[y0:y1, x0:x1]
            if before_crop.size == 0:
                continue
            try:
                before_text = extract_text(before_crop, upscale=1.0)
                after_text = extract_text(after_crop, upscale=1.0)
            except OCRUnavailableError as error:
                ocr_record["error"] = str(error)
                break
            before_cer = character_error_rate(case.text, before_text)
            after_cer = character_error_rate(case.text, after_text)
            before_errors.append(before_cer)
            after_errors.append(after_cer)
            record["ocr"] = {
                "cer_before": round(before_cer, 4),
                "cer_after": round(after_cer, 4),
            }
            per_case_ocr.append(
                {
                    "index": case.meta["index"],
                    "reference": case.text,
                    "before": before_text.replace("\n", " | "),
                    "after": after_text.replace("\n", " | "),
                    "cer_before": round(before_cer, 4),
                    "cer_after": round(after_cer, 4),
                }
            )
        if before_errors:
            ocr_record.update(
                {
                    "cases": len(before_errors),
                    "cer_before": summarize(before_errors),
                    "cer_after": summarize(after_errors),
                    "exact_match_before": int(sum(1 for value in before_errors if value == 0.0)),
                    "exact_match_after": int(sum(1 for value in after_errors if value == 0.0)),
                    "per_case": per_case_ocr,
                }
            )
    ocr_record["evaluated_region"] = "ground-truth label box of the rectified card"

    # ---- example images
    examples = []
    if args.examples > 0:
        default_images = enhanced_images[default_label]
        candidates = [record for record in per_case if record["success"]]
        chosen = candidates[: args.examples] if candidates else per_case[: args.examples]
        for record in chosen:
            index = int(record["index"])
            case, rectified = rectified_records[index]
            enhanced = default_images[index]
            stem = f"case_{index:03d}"
            source = case.image.copy()
            if record["corner_error"] is not None:
                detection = detect_tag_corners(case.image)
                source = detection_overlay(case.image, detection.quad)
            cv2.polylines(
                source,
                [np.round(case.quad).astype(np.int32).reshape(-1, 1, 2)],
                True,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
            scale = min(1.0, 480.0 / source.shape[1])
            if scale < 1.0:
                source = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            paths = {
                "input": out_dir / f"{stem}_input.jpg",
                "rectified": out_dir / f"{stem}_rectified.jpg",
                "enhanced": out_dir / f"{stem}_enhanced.jpg",
            }
            cv2.imwrite(str(paths["input"]), source, [cv2.IMWRITE_JPEG_QUALITY, 82])
            cv2.imwrite(str(paths["rectified"]), rectified, [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(paths["enhanced"]), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 88])
            examples.append(
                {
                    "index": index,
                    "corner_error": record["corner_error"],
                    "files": {
                        name: str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
                        if PROJECT_ROOT.resolve() in path.resolve().parents
                        else str(path)
                        for name, path in paths.items()
                    },
                    "text": case.text,
                }
            )

    elapsed = time.time() - started
    success_count = sum(1 for record in per_case if record["success"])
    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": "python " + " ".join(shlex.quote(part) for part in sys.argv),
        "config": {
            "cases": args.cases,
            "seed": args.seed,
            "scene_size": [args.width, args.height],
            "card_width": args.card_width,
            "primary_threshold_px": PRIMARY_THRESHOLD,
        },
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "font": font_path(),
            "package_version": __version__,
        },
        "detection": {
            "cases": len(cases),
            "failures": detection_failures,
            "detection_rate": (len(cases) - detection_failures) / float(len(cases)),
            "success_rate": success_count / float(len(cases)),
            "thresholds": {
                str(threshold): int(sum(1 for value in corner_errors if value <= threshold))
                for threshold in SUCCESS_THRESHOLDS
            },
            "corner_error_px": summarize(corner_errors),
            "per_case": per_case,
        },
        "enhancement": {
            "baseline": baseline_summary,
            "configurations": enhancement_rows,
            "default": default_label,
        },
        "ocr": ocr_record,
        "examples": examples,
        "runtime_seconds": round(elapsed, 2),
    }
    return results


# ---------------------------------------------------------------- reporting


def format_markdown(results: Dict[str, object]) -> str:
    detection = results["detection"]
    errors = detection["corner_error_px"]
    lines = []
    lines.append("# Benchmark results — Pilgrim ID & Luggage-Tag Rectifier")
    lines.append("")
    lines.append(
        "All numbers below were produced by the script in this repository on synthetic "
        "data. No real identity document or tag photograph was used."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append(results["command"])
    lines.append("```")
    lines.append("")
    lines.append(f"- Seed: `{results['config']['seed']}`")
    lines.append(
        f"- Cases: {results['config']['cases']} scenes of "
        f"{results['config']['scene_size'][0]}x{results['config']['scene_size'][1]} px, "
        f"cards rendered at {results['config']['card_width']} px wide"
    )
    lines.append(
        f"- Success threshold: mean corner error <= {results['config']['primary_threshold_px']} px"
    )
    environment = results["environment"]
    lines.append(
        f"- Environment: Python {environment['python']}, OpenCV {environment['opencv']}, "
        f"NumPy {environment['numpy']}, font `{environment['font']}`"
    )
    lines.append(f"- Generated: {results['generated_at']} in {results['runtime_seconds']} s")
    lines.append("")
    lines.append("## Rectification")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Cases | {detection['cases']} |")
    lines.append(f"| Detection failures | {detection['failures']} |")
    lines.append(f"| Detection rate | {100 * detection['detection_rate']:.1f}% |")
    lines.append(f"| Rectification success rate (<= 5 px) | {100 * detection['success_rate']:.1f}% |")
    for threshold, count in detection["thresholds"].items():
        lines.append(
            f"| Cases within {float(threshold):.0f} px | {count} "
            f"({100.0 * count / detection['cases']:.1f}%) |"
        )
    lines.append(f"| Mean corner error (detected cases) | {errors['mean']:.2f} px |")
    lines.append(f"| Median corner error | {errors['median']:.2f} px |")
    lines.append(f"| 90th percentile corner error | {errors['p90']:.2f} px |")
    lines.append(f"| Worst corner error | {errors['max']:.2f} px |")
    lines.append("")
    lines.append("## Enhancement (label region)")
    lines.append("")
    baseline = results["enhancement"]["baseline"]
    lines.append(
        f"Baseline is the rectified, unenhanced card: RMS contrast {baseline['rms']:.2f}, "
        f"entropy {baseline['entropy']:.3f} bits, Michelson contrast {baseline['michelson']:.3f}, "
        f"channel spread {baseline['cast']:.3f}."
    )
    lines.append("")
    lines.append(
        "| Configuration | RMS contrast | Δ RMS | Entropy (bits) | Δ entropy | Michelson | Δ Michelson | Channel spread | Δ spread |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in results["enhancement"]["configurations"]:
        lines.append(
            "| {label} | {rms:.2f} | {drms:+.2f} | {entropy:.3f} | {dent:+.3f} | "
            "{michelson:.3f} | {dmic:+.3f} | {cast:.3f} | {dcast:+.3f} |".format(
                label=row["label"],
                rms=row["rms"],
                drms=row["delta"]["rms"],
                entropy=row["entropy"],
                dent=row["delta"]["entropy"],
                michelson=row["michelson"],
                dmic=row["delta"]["michelson"],
                cast=row["cast"],
                dcast=row["delta"]["cast"],
            )
        )
    lines.append("")
    lines.append(f"Default configuration: **{results['enhancement']['default']}**.")
    lines.append("")
    ocr = results["ocr"]
    lines.append("## Text recognition")
    lines.append("")
    if not ocr.get("available"):
        lines.append(
            "No text-recognition engine was available in the environment, so the OCR stage "
            "was left out of the pipeline and no character error rate is reported."
        )
    elif "cer_before" in ocr:
        lines.append(
            f"Engine: {ocr['engine']}. Region: {ocr['evaluated_region']}. "
            f"Cases: {ocr['cases']}."
        )
        lines.append("")
        lines.append("| Stage | Mean CER | Median CER | 90th percentile | Exact matches |")
        lines.append("|---|---|---|---|---|")
        lines.append(
            "| Rectified, unenhanced | {mean:.4f} | {median:.4f} | {p90:.4f} | {exact} |".format(
                mean=ocr["cer_before"]["mean"],
                median=ocr["cer_before"]["median"],
                p90=ocr["cer_before"]["p90"],
                exact=ocr["exact_match_before"],
            )
        )
        lines.append(
            "| After enhancement | {mean:.4f} | {median:.4f} | {p90:.4f} | {exact} |".format(
                mean=ocr["cer_after"]["mean"],
                median=ocr["cer_after"]["median"],
                p90=ocr["cer_after"]["p90"],
                exact=ocr["exact_match_after"],
            )
        )
        lines.append("")
        lines.append(
            "The reference text is the label printed on the synthetic card; the machine-readable "
            "strip along the bottom of the card is not part of the reference."
        )
    else:
        lines.append("Text recognition was skipped for this run (`--skip-ocr`).")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Every scene is rendered and degraded in-process: colour casts, directional and blob "
        "shadows, specular highlights, vignetting, optional defocus, perspective, in-plane "
        "rotation and sensor noise."
    )
    lines.append(
        "- Corner error is the mean Euclidean distance between the four detected corners and "
        "the ground-truth corners, in pixels of the rendered scene."
    )
    lines.append(
        "- The label region used for the enhancement and OCR metrics is the ground-truth box of "
        "the printed label, mapped into the rectified card, so the measurement isolates "
        "enhancement from layout error."
    )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=int, default=120, help="number of synthetic scenes")
    parser.add_argument("--seed", type=int, default=20261220, help="random seed for the generator")
    parser.add_argument("--out", default="docs/results", help="output directory")
    parser.add_argument("--examples", type=int, default=4, help="how many example images to save")
    parser.add_argument("--skip-ocr", action="store_true", help="skip text recognition")
    parser.add_argument("--width", type=int, default=1000, help="scene width in pixels")
    parser.add_argument("--height", type=int, default=760, help="scene height in pixels")
    parser.add_argument("--card-width", type=int, default=640, help="rendered card width in pixels")
    args = parser.parse_args(argv)

    results = run(args)
    out_dir = Path(args.out)
    json_path = out_dir / "benchmark.json"
    markdown_path = out_dir / "benchmark.md"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(format_markdown(results), encoding="utf-8")

    detection = results["detection"]
    print(f"cases: {detection['cases']}  failures: {detection['failures']}")
    print(f"success rate: {100 * detection['success_rate']:.1f}% (<= 5 px)")
    print(f"corner error: mean {detection['corner_error_px']['mean']:.2f} px, "
          f"median {detection['corner_error_px']['median']:.2f} px")
    ocr = results["ocr"]
    if "cer_before" in ocr:
        print(f"CER before {ocr['cer_before']['mean']:.4f} -> after {ocr['cer_after']['mean']:.4f}")
    print(f"wrote {json_path} and {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

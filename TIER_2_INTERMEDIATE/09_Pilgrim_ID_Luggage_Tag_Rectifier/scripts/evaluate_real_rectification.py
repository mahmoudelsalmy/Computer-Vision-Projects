"""Measure rectification and enhancement on real photographed receipts (CORD v2).

The synthetic benchmark in ``scripts/benchmark.py`` reports corner error against
known corners. This script does something different, on real data: it takes the
four-point quad of each annotated receipt line as the ground truth, rectifies
that quad with the project's own homography, and measures two things.

**Geometry.** A receipt photographed at an angle has skewed text lines. Before
rectification the tilt of a line is the angle of the best-fit line through its
word centres; after the homography the same word centres are measured again. The
residual tilt is real evidence that the warp removed the skew, and it needs no
ground-truth corners beyond the annotation the dataset already provides.

**Text.** The same line is read by Tesseract in three states: the raw
axis-aligned crop, the rectified crop, and the rectified crop after the project's
default enhancement chain (shades-of-gray white balance, illumination
flattening, CLAHE). Character error rate is measured against the annotated line
text. This is the metric the project actually cares about: does rectifying and
enhancing help an OCR engine read a real receipt?

CORD v2 is photographed receipts, not store price tags. The numbers describe
receipt lines; the geometry of a receipt line is the same problem as the geometry
of a printed tag, but the material is different and the README says so.

Usage::

    python scripts/evaluate_real_rectification.py --receipts 40 --max-lines 400
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import cord  # noqa: E402
from tagrect.geometry import quad_aspect, side_lengths  # noqa: E402
from tagrect.illumination import correct_illumination  # noqa: E402
from tagrect.ocr import extract_text, is_available as ocr_is_available, unavailable_reason  # noqa: E402
from tagrect.rectification import warp_to_canonical  # noqa: E402

ROOT = PROJECT_ROOT / "data" / "input" / "cord"
RESULTS_JSON = PROJECT_ROOT / "docs" / "results" / "cord_real.json"
RESULTS_MD = PROJECT_ROOT / "docs" / "results" / "cord_real.md"
FIGURE_DIR = PROJECT_ROOT / "docs" / "results" / "cord_real"

MIN_LINE_HEIGHT = 10.0
MIN_REFERENCE_CHARS = 3
TARGET_OCR_HEIGHT = 42.0


def bbox_of(quad: np.ndarray) -> Tuple[int, int, int, int]:
    x0 = int(np.floor(quad[:, 0].min()))
    y0 = int(np.floor(quad[:, 1].min()))
    x1 = int(np.ceil(quad[:, 0].max()))
    y1 = int(np.ceil(quad[:, 1].max()))
    return x0, y0, x1, y1


def crop_bbox(image: np.ndarray, quad: np.ndarray, pad: int = 2) -> Optional[np.ndarray]:
    x0, y0, x1, y1 = bbox_of(quad)
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(image.shape[1], x1 + pad)
    y1 = min(image.shape[0], y1 + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return image[y0:y1, x0:x1]


def upscale_factor(height: int) -> float:
    if height <= 0:
        return 1.0
    return float(np.clip(TARGET_OCR_HEIGHT / height, 1.0, 4.0))


def quad_tilt(quad) -> Optional[float]:
    """Angle of the quad's top edge, used when a line has a single word."""
    points = np.asarray(quad, dtype=np.float64)
    top = points[1] - points[0]
    if abs(float(top[0])) < 1e-6:
        return None
    return float(np.degrees(np.arctan2(float(top[1]), float(top[0]))))


def map_points(points: Sequence[Tuple[float, float]], transform: np.ndarray) -> List[Tuple[float, float]]:
    if not points:
        return []
    array = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(array, transform).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in mapped]


def evaluate_line(image: np.ndarray, line: Dict[str, object]) -> Optional[Dict[str, object]]:
    quad = np.asarray(line["quad"], dtype=np.float32)
    top, right, bottom, left = side_lengths(quad)
    line_height = 0.5 * (left + right)
    reference = cord.normalise_text(str(line["text"]))
    if line_height < MIN_LINE_HEIGHT or len(reference) < MIN_REFERENCE_CHARS:
        return None
    aspect = quad_aspect(quad)
    if not np.isfinite(aspect) or aspect <= 0.2:
        return None
    try:
        warped, _, transform = warp_to_canonical(image, quad, aspect=aspect)
    except ValueError:
        return None

    centres = cord.word_centres(line["words"])
    tilt_before = cord.tilt_degrees(centres)
    if tilt_before is None:
        tilt_before = quad_tilt(quad)
    tilt_after = cord.tilt_degrees(map_points(centres, transform))
    if tilt_after is None:
        tilt_after = quad_tilt(map_points([tuple(p) for p in quad], transform))

    record: Dict[str, object] = {
        "reference": reference,
        "line_height_px": round(line_height, 1),
        "aspect": round(aspect, 3),
        "tilt_before_deg": None if tilt_before is None else round(tilt_before, 2),
        "tilt_after_deg": None if tilt_after is None else round(tilt_after, 2),
    }

    if ocr_is_available():
        raw = crop_bbox(image, quad)
        texts: Dict[str, str] = {}
        if raw is not None:
            texts["raw"] = extract_text(raw, psm=7, upscale=upscale_factor(raw.shape[0]))
        texts["rectified"] = extract_text(
            warped, psm=7, upscale=upscale_factor(warped.shape[0])
        )
        enhanced = correct_illumination(
            warped,
            white_balance_method="shades_of_gray",
            flatten=True,
            clahe=True,
        )
        texts["rectified_enhanced"] = extract_text(
            enhanced, psm=7, upscale=upscale_factor(enhanced.shape[0])
        )
        for name, text in texts.items():
            record[f"cer_{name}"] = round(cord.character_error_rate(reference, text), 4)
            record[f"text_{name}"] = text[:120]
    return record


def summarise(records: Sequence[Dict[str, object]], key: str) -> Dict[str, object]:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
        "p90": round(sorted(values)[int(0.9 * (len(values) - 1))], 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def geometry_summary(records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    before = [abs(float(r["tilt_before_deg"])) for r in records if r.get("tilt_before_deg") is not None]
    after = [abs(float(r["tilt_after_deg"])) for r in records if r.get("tilt_after_deg") is not None]
    paired = [
        (abs(float(r["tilt_before_deg"])), abs(float(r["tilt_after_deg"])))
        for r in records
        if r.get("tilt_before_deg") is not None and r.get("tilt_after_deg") is not None
    ]
    reductions = [b - a for b, a in paired]
    return {
        "lines_with_tilt": len(paired),
        "mean_abs_tilt_before_deg": round(statistics.fmean(before), 3) if before else None,
        "mean_abs_tilt_after_deg": round(statistics.fmean(after), 3) if after else None,
        "median_abs_tilt_before_deg": round(statistics.median(before), 3) if before else None,
        "median_abs_tilt_after_deg": round(statistics.median(after), 3) if after else None,
        "p90_abs_tilt_before_deg": round(sorted(before)[int(0.9 * (len(before) - 1))], 3) if before else None,
        "p90_abs_tilt_after_deg": round(sorted(after)[int(0.9 * (len(after) - 1))], 3) if after else None,
        "share_within_1deg_before": round(sum(1 for value in before if value <= 1.0) / len(before), 3) if before else None,
        "share_within_1deg_after": round(sum(1 for value in after if value <= 1.0) / len(after), 3) if after else None,
        "mean_reduction_deg": round(statistics.fmean(reductions), 3) if reductions else None,
        "lines_improved": sum(1 for value in reductions if value > 0.05),
        "lines_worsened": sum(1 for value in reductions if value < -0.05),
    }


def write_markdown(payload: Dict[str, object]) -> None:
    geometry = payload["geometry"]
    lines: List[str] = []
    lines.append("# Real-data evaluation: CORD v2 receipt lines")
    lines.append("")
    lines.append(
        "Generated by `scripts/evaluate_real_rectification.py` from the committed subset "
        "manifest. CORD v2 is photographed receipts, not store price tags."
    )
    lines.append("")
    lines.append(f"- dataset: {payload['dataset']} ({payload['dataset_url']})")
    lines.append(f"- licence: {payload['licence']} ({payload['licence_url']})")
    lines.append(f"- attribution: {payload['attribution']}")
    lines.append(f"- receipts: {payload['receipts']}, lines evaluated: {payload['lines_evaluated']}")
    lines.append("")
    lines.append("## Geometry: residual tilt of the line after rectification")
    lines.append("")
    lines.append("| measure | before | after |")
    lines.append("| ------- | ------ | ----- |")
    lines.append(
        f"| mean abs tilt (deg) | {geometry['mean_abs_tilt_before_deg']} | {geometry['mean_abs_tilt_after_deg']} |"
    )
    lines.append(
        f"| median abs tilt (deg) | {geometry['median_abs_tilt_before_deg']} | {geometry['median_abs_tilt_after_deg']} |"
    )
    lines.append(
        f"| 90th percentile abs tilt (deg) | {geometry['p90_abs_tilt_before_deg']} | {geometry['p90_abs_tilt_after_deg']} |"
    )
    lines.append(
        f"| share within 1 deg | {geometry['share_within_1deg_before']} | {geometry['share_within_1deg_after']} |"
    )
    lines.append("")
    lines.append(
        f"Mean reduction {geometry['mean_reduction_deg']} deg over {geometry['lines_with_tilt']} lines; "
        f"{geometry['lines_improved']} improved, {geometry['lines_worsened']} worsened."
    )
    lines.append("")
    ocr = payload.get("ocr", {})
    if ocr:
        lines.append("## Text: character error rate")
        lines.append("")
        lines.append("| state | mean CER | median CER | p90 CER | exact matches |")
        lines.append("| ----- | -------- | ---------- | ------- | ------------- |")
        for state, summary in ocr.items():
            lines.append(
                f"| {state} | {summary['mean']} | {summary['median']} | {summary['p90']} | "
                f"{summary['exact']} / {summary['count']} |"
            )
        lines.append("")
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figures(
    manifest: Dict[str, object],
    receipts: Sequence[Dict[str, object]],
    records_by_receipt: Dict[int, List[Dict[str, object]]],
) -> List[str]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    for entry in manifest["images"][:2]:
        image = cv2.imread(str(ROOT / "images" / entry["file"]))
        if image is None:
            continue
        index = int(entry["index"])
        if index >= len(receipts):
            continue
        receipt = receipts[index]
        annotated = image.copy()
        strips: List[np.ndarray] = []
        for line in receipt["lines"]:
            quad = np.asarray(line["quad"], dtype=np.float32).astype(np.int32)
            cv2.polylines(annotated, [quad], True, (0, 220, 255), 1)
            aspect = quad_aspect(quad)
            if not np.isfinite(aspect) or aspect <= 0.2:
                continue
            try:
                warped, _, _ = warp_to_canonical(image, quad, aspect=aspect)
            except ValueError:
                continue
            target_w = 360
            scale = target_w / float(warped.shape[1])
            strip = cv2.resize(
                warped,
                (target_w, max(12, int(warped.shape[0] * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
            strips.append(strip)
            if len(strips) >= 10:
                break
        cv2.putText(
            annotated,
            "CORD v2 receipt with annotated line quads (CC BY 4.0)",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if annotated.shape[1] > 900:
            scale = 900.0 / annotated.shape[1]
            annotated = cv2.resize(
                annotated,
                (900, int(annotated.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )
        first = FIGURE_DIR / f"receipt_{index:03d}_quads.jpg"
        cv2.imwrite(str(first), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        written.append(str(first.relative_to(PROJECT_ROOT)))
        if strips:
            height = sum(strip.shape[0] + 6 for strip in strips)
            canvas = np.full((height, 380, 3), 255, np.uint8)
            y = 0
            for strip in strips:
                canvas[y:y + strip.shape[0], 10:10 + strip.shape[1]] = strip
                y += strip.shape[0] + 6
            second = FIGURE_DIR / f"receipt_{index:03d}_rectified_lines.jpg"
            cv2.imwrite(str(second), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            written.append(str(second.relative_to(PROJECT_ROOT)))
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=int, default=40)
    parser.add_argument("--max-lines", type=int, default=400)
    parser.add_argument("--figures", action="store_true", default=True)
    args = parser.parse_args()

    manifest = cord.load_manifest(ROOT)
    if manifest is None:
        raise SystemExit(f"subset manifest missing: {cord.subset_paths(ROOT)['manifest']}")
    if not ocr_is_available():
        raise SystemExit(f"OCR unavailable: {unavailable_reason()}")

    records: List[Dict[str, object]] = []
    per_receipt: Dict[int, List[Dict[str, object]]] = {}
    receipts = cord.load_receipts(cord.subset_paths(ROOT)["parquet"], len(manifest["images"]))
    for entry, receipt in zip(manifest["images"], receipts):
        if len(records) >= args.max_lines:
            break
        image = cv2.imread(str(ROOT / "images" / entry["file"]))
        if image is None:
            continue
        receipt_records = []
        for line in receipt["lines"]:
            if len(records) >= args.max_lines:
                break
            record = evaluate_line(image, line)
            if record is None:
                continue
            record["receipt"] = int(entry["index"])
            records.append(record)
            receipt_records.append(record)
        per_receipt[int(entry["index"])] = receipt_records

    if not records:
        raise SystemExit("no lines evaluated")

    ocr_summary: Dict[str, object] = {}
    for state in ("raw", "rectified", "rectified_enhanced"):
        key = f"cer_{state}"
        values = [float(record[key]) for record in records if record.get(key) is not None]
        if not values:
            continue
        exact = sum(
            1 for record in records if record.get(key) is not None and float(record[key]) <= 1e-9
        )
        ocr_summary[state] = {
            **summarise(records, key),
            "exact": exact,
        }

    payload = {
        "dataset": manifest["dataset"],
        "dataset_url": manifest["dataset_url"],
        "licence": manifest["licence"],
        "licence_url": manifest["licence_url"],
        "attribution": manifest["attribution"],
        "receipts": len(per_receipt),
        "lines_evaluated": len(records),
        "note": (
            "CORD v2 is photographed receipts with per-line quads. The line quad "
            "is the ground truth here: it is warped with the project's own "
            "homography and the residual tilt of the word centres is measured "
            "before and after."
        ),
        "filters": {
            "min_line_height_px": MIN_LINE_HEIGHT,
            "min_reference_chars": MIN_REFERENCE_CHARS,
        },
        "geometry": geometry_summary(records),
        "ocr": ocr_summary,
        "lines": records,
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload)
    figures = make_figures(manifest, receipts, per_receipt) if args.figures else []
    print(f"receipts {payload['receipts']}, lines {payload['lines_evaluated']}")
    print(f"geometry: {payload['geometry']}")
    for state, summary in ocr_summary.items():
        print(f"ocr {state}: mean CER {summary['mean']}, median {summary['median']}")
    print(f"wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_MD.relative_to(PROJECT_ROOT)}")
    for path in figures:
        print(f"figure {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure the pipeline against physically measured produce in your own captures.

The synthetic benchmark in ``scripts/benchmark.py`` knows the true size of every
rendered item. This script does the same job for real photographs: it reads a
folder of captures and a CSV of caliper measurements, runs the pipeline on each
photo, and reports the error against the measured size.

One item per photograph is assumed, which is what the capture protocol in
``docs/real-data.md`` asks for: the item and the whole printed marker inside the
frame, with the item's longest dimension and the perpendicular dimension
measured by hand. When a photo contains more than one detected item, the one with
the largest area is taken as the photographed item and the extra detections are
counted in the summary so the capture can be repeated.

CSV columns (header required)::

    image,item,length_mm,width_mm
    photos/tomato_01.jpg,tomato 1,68,61

``image`` is relative to the captures folder; ``length_mm`` is the longest
dimension and ``width_mm`` the perpendicular one.

Usage::

    python scripts/evaluate_capture.py --captures data/input/capture
    python scripts/evaluate_capture.py --captures data/input/capture --marker square
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import calibration as calibration_module  # noqa: E402
from src import pipeline  # noqa: E402
from src import segmentation as segmentation_module  # noqa: E402

REQUIRED_COLUMNS = ("image", "item", "length_mm", "width_mm")
DEFAULT_CAPTURES = PROJECT_ROOT / "data" / "input" / "capture"
DEFAULT_RESULTS = PROJECT_ROOT / "docs" / "results" / "real_capture.json"
DEFAULT_MARKDOWN = PROJECT_ROOT / "docs" / "results" / "real_capture.md"


def parse_measurements(path: Path) -> List[Dict[str, object]]:
    """Read the capture CSV and validate every row."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"measurements file not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in REQUIRED_COLUMNS
                   if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"measurements CSV is missing columns: {missing}")
        rows: List[Dict[str, object]] = []
        for number, row in enumerate(reader, start=2):
            image = (row["image"] or "").strip()
            if not image:
                raise ValueError(f"row {number}: empty image name")
            try:
                length = float(row["length_mm"])
                width = float(row["width_mm"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"row {number}: sizes must be numbers") from error
            if not np.isfinite([length, width]).all() or length <= 0 or width <= 0:
                raise ValueError(f"row {number}: sizes must be positive")
            if length < width:
                raise ValueError(
                    f"row {number}: length_mm must be the longest dimension")
            rows.append({"image": image, "item": (row["item"] or "").strip(),
                         "length_mm": length, "width_mm": width})
    if not rows:
        raise ValueError("measurements CSV holds no rows")
    return rows


def make_calibration(image: np.ndarray, marker: str, marker_side_mm: float,
                     marker_id: int, dictionary: str):
    return calibration_module.calibrate_from_image(
        image, marker=marker, marker_side_mm=marker_side_mm,
        marker_id=marker_id, dictionary=dictionary,
    )


def evaluate_row(captures: Path, row: Dict[str, object], marker: str,
                 marker_side_mm: float, marker_id: int, dictionary: str) -> Dict[str, object]:
    """Run the pipeline on one capture and compare it with the measured size."""
    path = captures / str(row["image"])
    record: Dict[str, object] = {
        "image": str(row["image"]),
        "item": row["item"],
        "length_mm": row["length_mm"],
        "width_mm": row["width_mm"],
        "status": "ok",
        "items_detected": 0,
        "measured_length_mm": None,
        "measured_width_mm": None,
        "length_error_mm": None,
        "width_error_mm": None,
    }
    image = cv2.imread(str(path))
    if image is None:
        record["status"] = "unreadable"
        return record
    try:
        calibration = make_calibration(image, marker, marker_side_mm, marker_id, dictionary)
    except calibration_module.CalibrationError:
        record["status"] = "no_marker"
        return record
    try:
        result = pipeline.analyze(image, calibration)
    except segmentation_module.SegmentationError:
        record["status"] = "segmentation_failed"
        return record

    record["items_detected"] = len(result.measurements)
    if not result.measurements:
        record["status"] = "no_produce"
        return record
    item = max(result.measurements, key=lambda measurement: measurement.area_mm2)
    record["measured_length_mm"] = round(float(item.width_mm), 2)
    record["measured_width_mm"] = round(float(item.height_mm), 2)
    record["length_error_mm"] = round(float(item.width_mm) - float(row["length_mm"]), 2)
    record["width_error_mm"] = round(float(item.height_mm) - float(row["width_mm"]), 2)
    record["tilt_deg"] = round(float(calibration.tilt_deg), 1)
    return record


def summarise(records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    scored = [record for record in records if record["status"] == "ok"]
    length_errors = [float(record["length_error_mm"]) for record in scored]
    width_errors = [float(record["width_error_mm"]) for record in scored]
    absolute = [abs(value) for value in length_errors + width_errors]
    relative = []
    for record in scored:
        relative.append(abs(float(record["length_error_mm"])) / float(record["length_mm"]))
        relative.append(abs(float(record["width_error_mm"])) / float(record["width_mm"]))
    return {
        "captures": len(records),
        "scored": len(scored),
        "items_measured": len(scored),
        "status_counts": {
            status: sum(1 for record in records if record["status"] == status)
            for status in ("ok", "unreadable", "no_marker", "segmentation_failed", "no_produce")
        },
        "photos_with_extra_items": sum(1 for record in records
                                       if int(record["items_detected"]) > 1),
        "mae_mm": float(statistics.fmean(absolute)) if absolute else None,
        "median_abs_error_mm": float(statistics.median(absolute)) if absolute else None,
        "mape": float(statistics.fmean(relative)) if relative else None,
        "bias_mm": (float(statistics.fmean(length_errors + width_errors))
                    if absolute else None),
        "length_mae_mm": (float(statistics.fmean([abs(value) for value in length_errors]))
                          if length_errors else None),
        "width_mae_mm": (float(statistics.fmean([abs(value) for value in width_errors]))
                         if width_errors else None),
    }


def _format(value: Optional[float], digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def write_markdown(path: Path, records: Sequence[Dict[str, object]],
                   metrics: Dict[str, object], captures: Path,
                   marker: str, marker_side_mm: float) -> None:
    lines = [
        "# Real-data evaluation: owner captures",
        "",
        "Generated by `scripts/evaluate_capture.py` from the photographs and the",
        "caliper measurements in the captures folder. The capture protocol is in",
        "`docs/real-data.md`. Photographs and the measurement CSV are never committed.",
        "",
        f"- captures folder: `{captures}`",
        f"- marker: {marker}, {marker_side_mm:.1f} mm side",
        f"- captures scored: {metrics['scored']} of {metrics['captures']}",
        "",
        "| measure | value |",
        "| ------- | ----- |",
        f"| items measured | {metrics['items_measured']} |",
        f"| MAE | {_format(metrics['mae_mm'])} mm |",
        f"| median absolute error | {_format(metrics['median_abs_error_mm'])} mm |",
        f"| length MAE | {_format(metrics['length_mae_mm'])} mm |",
        f"| width MAE | {_format(metrics['width_mae_mm'])} mm |",
        f"| MAPE | {_format(metrics['mape'] * 100 if metrics['mape'] is not None else None)} % |",
        f"| bias | {_format(metrics['bias_mm'])} mm |",
        f"| photos with more than one detection | {metrics['photos_with_extra_items']} |",
        "",
        "## Per capture",
        "",
        "| image | item | measured length x width (mm) | pipeline length x width (mm) "
        "| length error | width error | status |",
        "| ----- | ---- | ---------------------------- | --------------------------- "
        "| ------------ | ----------- | ------ |",
    ]
    for record in records:
        lines.append(
            f"| {record['image']} | {record['item']} | "
            f"{record['length_mm']} x {record['width_mm']} | "
            f"{_format(record['measured_length_mm'])} x {_format(record['measured_width_mm'])} | "
            f"{_format(record['length_error_mm'])} | {_format(record['width_error_mm'])} | "
            f"{record['status']} |"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=DEFAULT_CAPTURES,
                        help="folder holding the photographs and measurements.csv")
    parser.add_argument("--measurements", type=Path, default=None,
                        help="CSV of caliper measurements (default: <captures>/measurements.csv)")
    parser.add_argument("--marker", choices=["aruco", "square"], default="aruco")
    parser.add_argument("--marker-side-mm", type=float,
                        default=calibration_module.DEFAULT_MARKER_SIDE_MM)
    parser.add_argument("--marker-id", type=int, default=calibration_module.DEFAULT_MARKER_ID)
    parser.add_argument("--aruco-dictionary", default=calibration_module.DEFAULT_ARUCO_DICTIONARY)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args()

    measurements = args.measurements or (args.captures / "measurements.csv")
    try:
        rows = parse_measurements(measurements)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    records = [
        evaluate_row(args.captures, row, args.marker, args.marker_side_mm,
                     args.marker_id, args.aruco_dictionary)
        for row in rows
    ]
    metrics = summarise(records)

    args.results.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "owner captures",
        "protocol": "docs/real-data.md",
        "marker": args.marker,
        "marker_side_mm": args.marker_side_mm,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "metrics": metrics,
        "captures": records,
    }
    args.results.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.markdown, records, metrics, args.captures, args.marker,
                   args.marker_side_mm)

    print(f"captures            : {metrics['captures']}")
    print(f"scored              : {metrics['scored']}")
    print(f"MAE                 : {_format(metrics['mae_mm'])} mm")
    print(f"median abs error    : {_format(metrics['median_abs_error_mm'])} mm")
    print(f"MAPE                : {_format(metrics['mape'] * 100 if metrics['mape'] is not None else None)} %")
    print(f"bias                : {_format(metrics['bias_mm'])} mm")
    print(f"status counts       : {metrics['status_counts']}")
    print(f"results written     : {args.results}")
    print(f"summary written     : {args.markdown}")


if __name__ == "__main__":
    main()

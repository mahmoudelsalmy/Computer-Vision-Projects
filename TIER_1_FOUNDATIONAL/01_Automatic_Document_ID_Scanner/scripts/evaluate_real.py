"""Score the scanner on real photographed pages: SmartDoc 2015 Challenge 1.

``scripts/benchmark.py`` measures the detector on rendered pages. This script
measures the same pipeline, with the same definitions, on real frames from the
SmartDoc 2015 Challenge 1 collection: 1080p frames captured with a handheld
tablet, where the page is photographed at an angle under motion blur, focus blur,
shadows and specular highlights, on five different backgrounds. The annotated
page quadrilateral of every frame is the ground truth.

Metrics, per frame:

* whether the detector returned a quadrilateral at all;
* corner localisation error: mean Euclidean distance between the four detected
  corners and the annotated corners, after the correspondence that minimises the
  total distance is chosen, in pixels of the 1920 x 1080 frame;
* IoU between the detected and the annotated quadrilateral, computed exactly by
  convex polygon clipping;
* wall-clock time of the full scan pipeline.

A frame counts as a success when the detector returns a quadrilateral with
IoU >= 0.50, the same threshold the synthetic benchmark uses.

The subset is fetched by ``scripts/fetch_smartdoc.py``; this script only reads the
manifest it writes. No dataset file is committed.

Usage::

    python scripts/fetch_smartdoc.py
    python scripts/evaluate_real.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import smartdoc  # noqa: E402
from benchmark import draw_histogram, match_corners, quad_iou  # noqa: E402
from main import scan_document  # noqa: E402

IOU_SUCCESS_THRESHOLD = 0.5
EXAMPLE_MAX_SIDE = 900
EXAMPLE_JPEG_QUALITY = 80
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "input" / "smartdoc" / "manifest.json"
DEFAULT_RESULTS = PROJECT_ROOT / "docs" / "results" / "smartdoc_real.json"
DEFAULT_MARKDOWN = PROJECT_ROOT / "docs" / "results" / "smartdoc_real.md"


def _percentile(values: Sequence[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), fraction * 100.0))


def _mean(values: Sequence[float]) -> Optional[float]:
    return float(statistics.fmean(values)) if values else None


def _median(values: Sequence[float]) -> Optional[float]:
    return float(statistics.median(values)) if values else None


def score_frame(image: np.ndarray, truth: np.ndarray) -> Dict[str, object]:
    """Run the pipeline on one frame and score it against the annotated corners."""
    started = time.perf_counter()
    try:
        colour, binary, _, corners = scan_document(image)
    except RuntimeError:
        return {
            "detected": False,
            "runtime_ms": (time.perf_counter() - started) * 1000.0,
            "iou": 0.0,
            "corner_error_px": None,
            "detected_corners": None,
            "display_corners": None,
            "scans": None,
        }
    runtime_ms = (time.perf_counter() - started) * 1000.0
    detected = np.asarray(corners, dtype=np.float32)
    matched = match_corners(detected, truth)
    error = float(np.mean(np.linalg.norm(matched - truth, axis=1)))
    return {
        "detected": True,
        "runtime_ms": runtime_ms,
        "iou": quad_iou(matched, truth),
        "corner_error_px": error,
        "detected_corners": matched.round(2).tolist(),
        # The detector's own corner order, so an overlay draws a quadrilateral
        # rather than a crossed pair of diagonals.
        "display_corners": detected.round(2).tolist(),
        "scans": (colour, binary),
    }


def _group_metrics(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total = len(rows)
    detected = [row for row in rows if row["detected"]]
    successful = [row for row in detected if float(row["iou"]) >= IOU_SUCCESS_THRESHOLD]
    errors = [float(row["corner_error_px"]) for row in successful]
    ious = [float(row["iou"]) for row in detected]
    return {
        "frames": total,
        "detected": len(detected),
        "detection_rate": len(detected) / total if total else None,
        "success_rate": len(successful) / total if total else None,
        "mean_iou": _mean(ious),
        "median_iou": _median(ious),
        "mean_corner_error_px": _mean(errors),
        "median_corner_error_px": _median(errors),
    }


def summarise(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total = len(rows)
    detected = [row for row in rows if row["detected"]]
    successful = [row for row in detected if float(row["iou"]) >= IOU_SUCCESS_THRESHOLD]
    errors = [float(row["corner_error_px"]) for row in successful]
    ious = [float(row["iou"]) for row in detected]
    runtimes = [float(row["runtime_ms"]) for row in rows]
    failures = [row for row in rows if not row["detected"]]
    small_pages = [row for row in failures if float(row["page_area_fraction"]) < 0.08]

    by_background = {
        name: _group_metrics([row for row in rows if row["background"] == name])
        for name in sorted({str(row["background"]) for row in rows})
    }
    by_model_type = {
        name: _group_metrics([row for row in rows if row["model_type"] == name])
        for name in sorted({str(row["model_type"]) for row in rows})
    }

    return {
        "frames": total,
        "detection_rate": len(detected) / total if total else None,
        "success_rate": len(successful) / total if total else None,
        "mean_corner_error_px": _mean(errors),
        "median_corner_error_px": _median(errors),
        "p90_corner_error_px": _percentile(errors, 0.90),
        "p95_corner_error_px": _percentile(errors, 0.95),
        "max_corner_error_px": max(errors) if errors else None,
        "mean_iou": _mean(ious),
        "median_iou": _median(ious),
        "mean_runtime_ms": _mean(runtimes),
        "median_runtime_ms": _median(runtimes),
        "p95_runtime_ms": _percentile(runtimes, 0.95),
        "failures": {
            "no_detection": len(failures),
            "low_iou": len(detected) - len(successful),
            "no_detection_below_area_floor": len(small_pages),
        },
        "by_background": by_background,
        "by_model_type": by_model_type,
    }


def _downscale(image: np.ndarray, max_side: int = EXAMPLE_MAX_SIDE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / float(max(height, width)))
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(2, round(width * scale)), max(2, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def _overlay(image: np.ndarray, truth: np.ndarray, detected: Optional[np.ndarray]) -> np.ndarray:
    view = image.copy()
    cv2.polylines(view, [np.round(truth).astype(np.int32)], True, (0, 200, 0), 3)
    if detected is not None:
        cv2.polylines(view, [np.round(np.asarray(detected)).astype(np.int32)], True,
                      (0, 0, 255), 3)
    return view


def _write_examples(rows: Sequence[Dict[str, object]], examples_dir: Path,
                    examples: int) -> List[str]:
    """Save the best, median and worst frames, plus one rectified scan."""
    written: List[str] = []
    detected = [row for row in rows if row["detected"]]
    if not detected:
        return written
    by_quality = sorted(detected, key=lambda row: float(row["iou"]), reverse=True)
    picks = {"best": by_quality[0]}
    if len(by_quality) > 1:
        picks["median"] = by_quality[len(by_quality) // 2]
        picks["worst"] = by_quality[-1]
    if len(picks) > examples:
        keep = ["best", "median", "worst"][:examples]
        picks = {name: picks[name] for name in keep if name in picks}

    for name, row in picks.items():
        image = cv2.imread(str(row["abs_path"]))
        if image is None:
            continue
        view = _overlay(image, np.asarray(row["truth"]), row["display_corners"])
        target = examples_dir / f"real_case_smartdoc_{name}.jpg"
        cv2.imwrite(str(target), _downscale(view),
                    [int(cv2.IMWRITE_JPEG_QUALITY), EXAMPLE_JPEG_QUALITY])
        written.append(target.name)

    best = picks.get("best")
    if best is not None:
        image = cv2.imread(str(best["abs_path"]))
        if image is not None:
            colour, _ = scan_document(image)[0:2]
            target = examples_dir / "real_case_smartdoc_scan.jpg"
            cv2.imwrite(str(target), _downscale(colour),
                        [int(cv2.IMWRITE_JPEG_QUALITY), EXAMPLE_JPEG_QUALITY])
            written.append(target.name)
    return written


def _format(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _format_share(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f} %"


def write_markdown(path: Path, manifest: Dict[str, object], metrics: Dict[str, object],
                   examples: Sequence[str]) -> None:
    selection = manifest["selection"]
    lines = [
        "# Real-data evaluation: SmartDoc 2015 Challenge 1",
        "",
        "Generated by `scripts/evaluate_real.py` from `data/input/smartdoc/manifest.json`,",
        "which `scripts/fetch_smartdoc.py` writes. The frames are real 1920 x 1080 captures",
        "of printed pages, taken handheld with a tablet; the page quadrilateral annotated in",
        "every frame is the ground truth. No dataset file is committed.",
        "",
        f"- dataset: {manifest['dataset']} ({manifest['source']})",
        f"- licence: {manifest['licence']} ({manifest['licence_url']})",
        f"- attribution: {manifest['attribution']}",
        f"- frames: {metrics['frames']}, clips: {selection['clips']}, "
        f"{selection['frames_per_clip']} frames per clip, "
        f"{len(selection['backgrounds'])} backgrounds, {len(selection['models'])} documents",
        f"- selection: {selection['rule']}",
        "",
        "## Detection and corner accuracy",
        "",
        "| measure | value |",
        "| ------- | ----- |",
        f"| frames | {metrics['frames']} |",
        f"| detection rate | {_format_share(metrics['detection_rate'])} "
        f"({metrics['frames'] - metrics['failures']['no_detection']} / {metrics['frames']}) |",
        f"| success rate (IoU >= {IOU_SUCCESS_THRESHOLD:.2f}) | "
        f"{_format_share(metrics['success_rate'])} |",
        f"| mean corner error (successful) | {_format(metrics['mean_corner_error_px'])} px |",
        f"| median corner error (successful) | {_format(metrics['median_corner_error_px'])} px |",
        f"| 90th percentile corner error | {_format(metrics['p90_corner_error_px'])} px |",
        f"| worst corner error | {_format(metrics['max_corner_error_px'])} px |",
        f"| mean IoU (detected) | {_format(metrics['mean_iou'], 4)} |",
        f"| median IoU (detected) | {_format(metrics['median_iou'], 4)} |",
        f"| mean runtime | {_format(metrics['mean_runtime_ms'])} ms |",
        f"| 95th percentile runtime | {_format(metrics['p95_runtime_ms'])} ms |",
        "",
        "## By background",
        "",
        "| background | frames | detection | success | mean IoU | mean corner error |",
        "| ---------- | ------ | --------- | ------- | -------- | ----------------- |",
    ]
    for name, group in metrics["by_background"].items():
        lines.append(
            f"| {name} | {group['frames']} | {_format_share(group['detection_rate'])} | "
            f"{_format_share(group['success_rate'])} | {_format(group['mean_iou'], 4)} | "
            f"{_format(group['mean_corner_error_px'])} px |"
        )

    lines += [
        "",
        "## By document type",
        "",
        "| document type | frames | detection | success | mean IoU | mean corner error |",
        "| ------------- | ------ | --------- | ------- | -------- | ----------------- |",
    ]
    for name, group in metrics["by_model_type"].items():
        lines.append(
            f"| {name} | {group['frames']} | {_format_share(group['detection_rate'])} | "
            f"{_format_share(group['success_rate'])} | {_format(group['mean_iou'], 4)} | "
            f"{_format(group['mean_corner_error_px'])} px |"
        )

    failures = metrics["failures"]
    lines += [
        "",
        "## Failures",
        "",
        f"- no quadrilateral returned: {failures['no_detection']} frames",
        f"- quadrilateral returned with IoU below {IOU_SUCCESS_THRESHOLD:.2f}: "
        f"{failures['low_iou']} frames",
        f"- of the frames with no detection, {failures['no_detection_below_area_floor']} have an "
        "annotated page covering less than 8 % of the frame, which the detector rejects by "
        "construction before it looks at shape",
        "",
    ]
    if examples:
        lines += ["## Example frames", "", "Ground truth in green, detected quadrilateral in red.",
                  ""]
        for name in examples:
            lines.append(f"![{name}]({name})")
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--examples", type=int, default=3,
                        help="number of frames to save as example overlays")
    parser.add_argument("--examples-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.manifest.exists():
        parser.error(f"manifest not found: {args.manifest} (run scripts/fetch_smartdoc.py)")
    manifest = smartdoc.load_manifest(args.manifest)
    root = args.manifest.parent
    examples_dir = args.examples_dir or args.results.parent
    examples_dir.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for frame in manifest["frames"]:
        relative = str(frame["image_path"])
        path = root / "frames" / relative
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"cannot read frame: {path}")
        truth = np.asarray(frame["corners"], dtype=np.float32)
        scored = score_frame(image, truth)
        height, width = image.shape[:2]
        page_area = abs(float(cv2.contourArea(truth.reshape(-1, 1, 2))))
        row = {
            "image_path": relative,
            "background": frame["background"],
            "model": frame["model"],
            "model_type": frame["model_type"],
            "frame_index": frame["frame_index"],
            "page_area_fraction": page_area / float(width * height),
            "truth": truth.round(2).tolist(),
            "detected": scored["detected"],
            "runtime_ms": round(float(scored["runtime_ms"]), 3),
            "iou": round(float(scored["iou"]), 6),
            "corner_error_px": (None if scored["corner_error_px"] is None
                                else round(float(scored["corner_error_px"]), 3)),
            "detected_corners": scored["detected_corners"],
            "display_corners": scored["display_corners"],
            "abs_path": path,
        }
        rows.append(row)

    metrics = summarise(rows)
    examples = _write_examples(rows, examples_dir, args.examples)

    errors = [float(row["corner_error_px"]) for row in rows
              if row["detected"] and float(row["iou"]) >= IOU_SUCCESS_THRESHOLD]
    if errors:
        draw_histogram(errors, examples_dir / "smartdoc_corner_error_histogram.png")

    payload = {
        "dataset": manifest["dataset"],
        "source": manifest["source"],
        "archive": manifest["archive"],
        "licence": manifest["licence"],
        "licence_url": manifest["licence_url"],
        "attribution": manifest["attribution"],
        "citation": manifest["citation"],
        "archive_sha256": manifest.get("archive_sha256"),
        "selection": manifest["selection"],
        "iou_success_threshold": IOU_SUCCESS_THRESHOLD,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "metrics": metrics,
        "frames": [{key: value for key, value in row.items() if key != "abs_path"}
                   for row in rows],
    }
    args.results.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.markdown, manifest, metrics, examples)

    print(f"frames              : {metrics['frames']}")
    print(f"detection rate      : {metrics['detection_rate']:.3f}")
    print(f"success rate        : {metrics['success_rate']:.3f}")
    print(f"mean corner error   : {_format(metrics['mean_corner_error_px'])} px")
    print(f"median corner error : {_format(metrics['median_corner_error_px'])} px")
    print(f"mean IoU            : {_format(metrics['mean_iou'], 4)}")
    print(f"median IoU          : {_format(metrics['median_iou'], 4)}")
    print(f"mean runtime        : {_format(metrics['mean_runtime_ms'])} ms")
    print(f"failures            : {metrics['failures']}")
    print(f"results written     : {args.results}")
    print(f"summary written     : {args.markdown}")


if __name__ == "__main__":
    main()

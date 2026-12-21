"""Measure the grader on generated sheets and on third-party photographs.

Two experiments, reported separately:

1. Generated sheets. Filled copies of the committed template, either clean or
   degraded into something resembling a phone photograph. Answers are known,
   so per-question accuracy, sheet score error and flag rates can be measured.
   Thresholds are calibrated on one seed block and measured on a disjoint one.

2. Third-party photographs (OMRChecker samples, MIT licence). Those sheets use
   other layouts, so only sheet detection and rectification are measured, and
   the rectification verdicts come from evaluation/real_photo_labels.json,
   which records a visual inspection of each rectified output.

    python evaluation/run_evaluation.py --real-dir data/real_photos
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bubblesheet import detect, grading, imageops, pipeline, scoring, synth, template  # noqa: E402

ANSWER_KEY = [template.CHOICE_LETTERS[(index * 7 + 3) % template.N_CHOICES] for index in range(template.N_QUESTIONS)]


def sheet_metrics(result, truth: Dict) -> Dict:
    """Per-sheet measurements against the known answers."""
    predicted = [question.answer or None for question in result.questions]
    statuses = [question.status for question in result.questions]
    expected = truth["answers"]
    marks = truth["marks"]

    matches = [int(predicted[index] == expected[index]) for index in range(len(expected))]
    single = [index for index, value in enumerate(expected) if value is not None]
    blank = [index for index, value in enumerate(expected) if value is None and not marks[index]]
    multiple = [index for index, value in enumerate(expected) if value is None and marks[index]]

    true_correct = sum(1 for index, value in enumerate(expected) if value == ANSWER_KEY[index])
    predicted_correct = result.report.correct if result.report else 0

    return {
        "detected": True,
        "method": result.detection.method,
        "orientation": result.detection.orientation,
        "grid_source": result.grid.source,
        "grid_matched_ratio": result.grid.matched_ratio,
        "matches": matches,
        "single_total": len(single),
        "single_correct": sum(matches[index] for index in single),
        "blank_total": len(blank),
        "blank_correct": sum(1 for index in blank if statuses[index] == scoring.STATUS_BLANK),
        "multiple_total": len(multiple),
        "multiple_flagged": sum(1 for index in multiple if statuses[index] == scoring.STATUS_MULTIPLE),
        "flagged_total": sum(1 for status in statuses if status == scoring.STATUS_MULTIPLE),
        "flagged_correct": sum(1 for index, status in enumerate(statuses)
                               if status == scoring.STATUS_MULTIPLE and index in multiple),
        "score_error": abs(predicted_correct - true_correct),
        "score_true": true_correct,
        "score_predicted": predicted_correct,
        "runtime_s": sum(result.timings.values()),
    }


def failed_sheet_metrics(truth: Dict) -> Dict:
    total = len(truth["answers"])
    single = [index for index, value in enumerate(truth["answers"]) if value is not None]
    blank = [index for index, value in enumerate(truth["answers"]) if value is None and not truth["marks"][index]]
    multiple = [index for index, value in enumerate(truth["answers"]) if value is None and truth["marks"][index]]
    return {
        "detected": False,
        "method": "failed",
        "orientation": "none",
        "grid_source": "none",
        "grid_matched_ratio": 0.0,
        "matches": [0] * total,
        "single_total": len(single),
        "single_correct": 0,
        "blank_total": len(blank),
        "blank_correct": 0,
        "multiple_total": len(multiple),
        "multiple_flagged": 0,
        "flagged_total": 0,
        "flagged_correct": 0,
        "score_error": abs(0 - sum(1 for index, value in enumerate(truth["answers"]) if value == ANSWER_KEY[index])),
        "score_true": sum(1 for index, value in enumerate(truth["answers"]) if value == ANSWER_KEY[index]),
        "score_predicted": 0,
        "runtime_s": 0.0,
    }


def aggregate(rows: Sequence[Dict]) -> Dict:
    if not rows:
        return {}
    total_questions = sum(len(row["matches"]) for row in rows)
    return {
        "sheets": len(rows),
        "detection_success": sum(1 for row in rows if row["detected"]),
        "detection_rate": round(sum(1 for row in rows if row["detected"]) / len(rows), 4),
        "orientation_resolved": sum(1 for row in rows if row["orientation"] == "resolved"),
        "grid_detected": sum(1 for row in rows if row["grid_source"] == "detected"),
        "grid_detected_rate": round(sum(1 for row in rows if row["grid_source"] == "detected") / len(rows), 4),
        "questions": total_questions,
        "question_accuracy": round(sum(sum(row["matches"]) for row in rows) / total_questions, 4),
        "single_answer_questions": sum(row["single_total"] for row in rows),
        "single_answer_accuracy": round(
            sum(row["single_correct"] for row in rows) / max(1, sum(row["single_total"] for row in rows)), 4
        ),
        "blank_questions": sum(row["blank_total"] for row in rows),
        "blank_correct": sum(row["blank_correct"] for row in rows),
        "multiple_marked": sum(row["multiple_total"] for row in rows),
        "multiple_flagged": sum(row["multiple_flagged"] for row in rows),
        "flagged_total": sum(row["flagged_total"] for row in rows),
        "flagged_correct": sum(row["flagged_correct"] for row in rows),
        "review_rate": round(sum(row["flagged_total"] for row in rows) / total_questions, 4),
        "score_error_mean": round(statistics.fmean(row["score_error"] for row in rows), 3),
        "score_error_max": max(row["score_error"] for row in rows),
        "score_error_within_1": sum(1 for row in rows if row["score_error"] <= 1),
        "runtime_mean_s": round(statistics.fmean(row["runtime_s"] for row in rows), 3),
    }


def run_generated(seeds: Sequence[int], captured: bool, min_fill: float, review_ratio: float,
                  example_dir: Optional[Path] = None) -> Dict:
    rows: List[Dict] = []
    with tempfile.TemporaryDirectory() as workspace:
        for seed in seeds:
            image, truth = synth.make_case(seed, captured=captured)
            path = Path(workspace) / f"sheet_{seed}.png"
            cv2.imwrite(str(path), image)
            try:
                result = pipeline.grade_image(
                    path, key=ANSWER_KEY, min_fill=min_fill, review_ratio=review_ratio
                )
                row = sheet_metrics(result, truth)
                if example_dir is not None and seed == seeds[0]:
                    example_dir.mkdir(parents=True, exist_ok=True)
                    height = 900
                    resized = cv2.resize(image, (int(image.shape[1] * height / image.shape[0]), height),
                                         interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(example_dir / "example_input.png"), resized)
                    cv2.imwrite(str(example_dir / "example_rectified.png"),
                                cv2.resize(result.rectified, (620, 877), interpolation=cv2.INTER_AREA))
                    cv2.imwrite(str(example_dir / "example_scored.png"),
                                cv2.resize(result.annotated, (620, 877), interpolation=cv2.INTER_AREA))
            except (detect.SheetDetectionError, ValueError) as error:
                row = failed_sheet_metrics(truth)
                row["error"] = str(error)
            rows.append(row)
    summary = aggregate(rows)
    summary["methods"] = {
        method: sum(1 for row in rows if row["method"] == method)
        for method in sorted({row["method"] for row in rows})
    }
    return summary


def calibrate(seeds: Sequence[int]) -> Dict:
    """Sweep the two decision thresholds on a calibration block.

    Each sheet is detected and its bubbles measured once; only the decision
    step is repeated for every threshold pair.
    """
    measured = []
    with tempfile.TemporaryDirectory() as workspace:
        for seed in seeds:
            image, truth = synth.make_case(seed, captured=True)
            path = Path(workspace) / f"calibration_{seed}.png"
            cv2.imwrite(str(path), image)
            try:
                result = pipeline.grade_image(path)
            except (detect.SheetDetectionError, ValueError):
                continue
            measured.append((result, truth))

    grid_results = []
    for min_fill in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        for review_ratio in (0.40, 0.50, 0.60, 0.70, 0.80):
            correct = 0
            total = 0
            flagged = 0
            marked = 0
            flagged_right = 0
            for result, truth in measured:
                for question in result.questions:
                    decision = scoring.decide_question(
                        question.question, question.fills, min_fill, review_ratio
                    )
                    expected = truth["answers"][question.question]
                    predicted = decision.answer or None
                    total += 1
                    correct += int(predicted == expected)
                    if decision.status == scoring.STATUS_MULTIPLE:
                        flagged += 1
                        if expected is None and truth["marks"][question.question]:
                            flagged_right += 1
                    if expected is None and truth["marks"][question.question]:
                        marked += 1
            grid_results.append(
                {
                    "min_fill": min_fill,
                    "review_ratio": review_ratio,
                    "question_accuracy": round(correct / max(1, total), 4),
                    "review_rate": round(flagged / max(1, total), 4),
                    "multiple_flagged": flagged_right,
                    "multiple_marked": marked,
                }
            )
    best = max(
        grid_results,
        key=lambda row: (row["question_accuracy"], row["multiple_flagged"], -row["review_rate"]),
    )
    return {"best": best, "grid": grid_results}


def run_real_photos(real_dir: Path, labels_path: Path, example_dir: Optional[Path]) -> Dict:
    labels = {}
    if labels_path.exists():
        payload = json.loads(labels_path.read_text(encoding="utf-8"))
        labels = {entry["file"]: entry for entry in payload["images"]}

    files = sorted(path for path in real_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows = []
    for path in files:
        entry = {"file": path.name}
        started = time.perf_counter()
        try:
            image = imageops.load_image(path)
            detection = detect.detect_sheet(image)
            rectified = detect.rectify(image, detection.corners)
            entry.update(
                {
                    "detected": True,
                    "method": detection.method,
                    "orientation": detection.orientation,
                    "aspect": round(detection.aspect, 3),
                    "rectified_size": [rectified.shape[1], rectified.shape[0]],
                }
            )
            if example_dir is not None and not (example_dir / "real_rectified.png").exists():
                example_dir.mkdir(parents=True, exist_ok=True)
                height = 900
                cv2.imwrite(
                    str(example_dir / "real_input.png"),
                    cv2.resize(image, (int(image.shape[1] * height / image.shape[0]), height),
                               interpolation=cv2.INTER_AREA),
                )
                cv2.imwrite(str(example_dir / "real_rectified.png"),
                            cv2.resize(rectified, (620, 877), interpolation=cv2.INTER_AREA))
        except (detect.SheetDetectionError, ValueError) as error:
            entry.update({"detected": False, "method": "failed", "orientation": "none", "error": str(error)})
        entry["runtime_s"] = round(time.perf_counter() - started, 3)
        label = labels.get(path.name)
        if label:
            entry["geometry_ok"] = label["geometry_ok"]
            entry["orientation_ok"] = label["orientation_ok"]
        rows.append(entry)

    labelled = [row for row in rows if "geometry_ok" in row]
    summary = {
        "images": len(rows),
        "detected": sum(1 for row in rows if row["detected"]),
        "detection_rate": round(sum(1 for row in rows if row["detected"]) / max(1, len(rows)), 4),
        "methods": {
            method: sum(1 for row in rows if row["method"] == method)
            for method in sorted({row["method"] for row in rows})
        },
        "labelled": len(labelled),
        "geometry_ok": sum(1 for row in labelled if row["geometry_ok"]),
        "geometry_ok_rate": round(sum(1 for row in labelled if row["geometry_ok"]) / max(1, len(labelled)), 4),
        "orientation_ok": sum(1 for row in labelled if row["orientation_ok"]),
        "orientation_ok_rate": round(sum(1 for row in labelled if row["orientation_ok"]) / max(1, len(labelled)), 4),
        "runtime_mean_s": round(statistics.fmean(row["runtime_s"] for row in rows), 3),
        "per_image": rows,
    }
    return summary


def to_markdown(payload: Dict) -> str:
    generated = payload["generated"]
    lines = ["# Measured results", ""]
    lines.append("Generated from the committed template with `python evaluation/run_evaluation.py`.")
    lines.append("")
    lines.append("| Experiment | Sheets | Questions | Question accuracy | Sheet score error (mean / max) |")
    lines.append("|---|---|---|---|---|")
    for name in ("clean", "captured"):
        block = generated[name]
        lines.append(
            f"| {name} sheets | {block['sheets']} | {block['questions']} | "
            f"{block['question_accuracy'] * 100:.2f}% | {block['score_error_mean']} / {block['score_error_max']} |"
        )
    real = payload.get("real_photos")
    if real:
        lines.append("")
        lines.append("| Real photographs | Images | Detected | Geometry correct | Orientation correct |")
        lines.append("|---|---|---|---|---|")
        lines.append(
            f"| OMRChecker samples | {real['images']} | {real['detected']} | "
            f"{real['geometry_ok']} | {real['orientation_ok']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/results")
    parser.add_argument("--real-dir", default=None,
                        help="third-party photographs to test detection on; nothing is "
                             "downloaded here and the phase is skipped unless this is given")
    parser.add_argument("--labels", default="evaluation/real_photo_labels.json")
    parser.add_argument("--eval-sheets", type=int, default=40)
    parser.add_argument("--clean-sheets", type=int, default=20)
    parser.add_argument("--min-fill", type=float, default=scoring.DEFAULT_MIN_FILL)
    parser.add_argument("--review-ratio", type=float, default=scoring.DEFAULT_REVIEW_RATIO)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--only", choices=["generated", "real", "calibration"], default=None,
                        help="Run one phase and merge into the existing metrics file.")
    parser.add_argument("--examples", action="store_true", default=True)
    parser.add_argument("--real-examples", action="store_true",
                        help="also write crops of the third-party photographs into --out")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    payload: Dict = {}
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload.setdefault("answer_key", "".join(ANSWER_KEY))
    payload.setdefault("thresholds", {"min_fill": args.min_fill, "review_ratio": args.review_ratio})

    run_generated_phase = args.only in (None, "generated")
    run_real_phase = (
        args.only in (None, "real")
        and args.real_dir is not None
        and Path(args.real_dir).is_dir()
    )
    run_calibration = args.calibrate or args.only == "calibration"

    if args.only == "real" and not run_real_phase:
        print("--only real needs an existing --real-dir; no photographs are fetched by "
              "this script (see evaluation/fetch_real_photos.py)", file=sys.stderr)
        return 1

    if run_calibration:
        calibration = calibrate(range(0, 10))
        payload["calibration"] = calibration
        print("calibration best:", calibration["best"])

    if run_generated_phase:
        print("generated: clean ...")
        payload["generated"] = {
            "clean": run_generated(range(200, 200 + args.clean_sheets), False, args.min_fill,
                                   args.review_ratio, out_dir if args.examples else None),
            "captured": run_generated(range(100, 100 + args.eval_sheets), True, args.min_fill,
                                      args.review_ratio, out_dir if args.examples else None),
        }

    if run_real_phase:
        print("real photographs ...")
        payload["real_photos"] = run_real_photos(
            Path(args.real_dir), Path(args.labels), out_dir if args.real_examples else None
        )

    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(to_markdown(payload), encoding="utf-8")

    for name in ("clean", "captured"):
        if name not in payload.get("generated", {}):
            continue
        block = payload["generated"][name]
        print(f"\n{name}: {block['sheets']} sheets, {block['questions']} questions")
        print(f"  detection {block['detection_success']}/{block['sheets']}  grid detected "
              f"{block['grid_detected']}/{block['sheets']}  orientation resolved {block['orientation_resolved']}")
        print(f"  question accuracy {block['question_accuracy'] * 100:.2f}%  "
              f"single-answer {block['single_answer_accuracy'] * 100:.2f}%")
        print(f"  blanks {block['blank_correct']}/{block['blank_questions']}  "
              f"multiple flagged {block['multiple_flagged']}/{block['multiple_marked']}  "
              f"review rate {block['review_rate'] * 100:.2f}%")
        print(f"  score error mean {block['score_error_mean']} max {block['score_error_max']}  "
              f"within 1 mark {block['score_error_within_1']}/{block['sheets']}  "
              f"runtime {block['runtime_mean_s']}s")
        print(f"  methods {block['methods']}")

    if "real_photos" in payload:
        real = payload["real_photos"]
        print(f"\nreal photographs: {real['images']} images, detected {real['detected']}")
        print(f"  methods {real['methods']}")
        print(f"  geometry correct {real['geometry_ok']}/{real['labelled']}  "
              f"orientation correct {real['orientation_ok']}/{real['labelled']}  "
              f"runtime {real['runtime_mean_s']}s")
    print(f"\nwrote {out_dir / 'metrics.json'} and {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

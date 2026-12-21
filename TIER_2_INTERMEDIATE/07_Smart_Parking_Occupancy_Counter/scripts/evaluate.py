"""Calibrate the detector on one PKLot sequence and evaluate it on the rest.

Outputs, all under ``docs/results/`` unless ``--results-dir`` says otherwise:

* ``metrics.json`` - per-sequence and aggregate metrics, including the
  false-flip rate before and after temporal smoothing;
* ``per_bay_metrics.csv`` - accuracy, precision and recall per bay;
* ``timeline_map.png`` - ground truth against predictions over one sequence;
* ``frames/`` - annotated example frames;
* ``annotated_sequence.mp4`` - annotated clip of the example sequence;
* ``timeline_example.csv`` - per-bay occupancy timeline for the example sequence.

The fitted detector is written to ``models/score_model.json`` and the
calibration sample to ``data/input/pklot/calibration_sample.json``.

    python scripts/evaluate.py
    python scripts/evaluate.py --window 5 --min-votes 3 --hysteresis 0.15
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from parking_occupancy.annotate import draw_overlay  # noqa: E402
from parking_occupancy.classify import ThresholdClassifier  # noqa: E402
from parking_occupancy.features import FEATURE_NAMES, FrameContext  # noqa: E402
from parking_occupancy.pipeline import OccupancyPipeline  # noqa: E402
from parking_occupancy.rois import load_rois  # noqa: E402
from parking_occupancy.scoring import LinearScoreModel, save_detector  # noqa: E402
from parking_occupancy.smoothing import HysteresisVoteSmoother  # noqa: E402
from parking_occupancy.timeline import TimelineRecorder  # noqa: E402

DATA_DIR = Path("data/input/pklot")
RESULTS_DIR = Path("docs/results")
MODEL_PATH = Path("models/score_model.json")
CALIBRATION_PATH = Path("data/input/pklot/calibration_sample.json")


def load_camera(data_dir: Path, camera: str) -> dict:
    rois = load_rois(data_dir / camera / "rois.json")
    ground_truth = json.loads((data_dir / camera / "ground_truth.json").read_text(encoding="utf-8"))
    return {"rois": rois, "ground_truth": ground_truth}


def collect_calibration(camera_data: dict, data_dir: Path, sequence: str) -> tuple[list, list]:
    rois = camera_data["rois"]
    frames = camera_data["ground_truth"]["sequences"][sequence]["frames"]
    rows: list[list[float]] = []
    labels: list[int] = []
    for frame_info in frames:
        image = cv2.imread(str(data_dir / sequence / "frames" / frame_info["file_name"]))
        if image is None:
            raise SystemExit(f"cannot read {frame_info['file_name']}; run scripts/fetch_pklot.py")
        context = FrameContext(image)
        for roi in rois:
            label = frame_info["labels"].get(roi.bay_id)
            if label is None:
                continue
            rows.append(context.features(roi).as_vector(FEATURE_NAMES))
            labels.append(int(label))
    return rows, labels


def run_sequence(camera_data: dict, data_dir: Path, sequence: str, model: LinearScoreModel,
                 classifier: ThresholdClassifier, window: int, min_votes: int,
                 hysteresis: float, strong_margin: float = 1.0) -> tuple[list[dict], list]:
    rois = camera_data["rois"]
    frames = camera_data["ground_truth"]["sequences"][sequence]["frames"]
    smoother = HysteresisVoteSmoother(classifier, window=window, min_votes=min_votes,
                                      hysteresis=hysteresis, strong_margin=strong_margin)
    pipeline = OccupancyPipeline(rois, model, classifier, smoother)
    recorder = TimelineRecorder()
    records: list[dict] = []
    for index, frame_info in enumerate(frames):
        image = cv2.imread(str(data_dir / sequence / "frames" / frame_info["file_name"]))
        if image is None:
            raise SystemExit(f"cannot read {frame_info['file_name']}; run scripts/fetch_pklot.py")
        result = pipeline.process(image, frame_index=index)
        recorder.add(result)
        labels = frame_info["labels"]
        records.append({
            "file_name": frame_info["file_name"],
            "timestamp": frame_info["timestamp"],
            "bays": {
                observation.bay_id: {
                    "label": labels.get(observation.bay_id),
                    "score": observation.score,
                    "raw": observation.raw_occupied,
                    "smoothed": observation.smoothed_occupied,
                }
                for observation in result.observations
            },
            "result": result,
            "image": image,
        })
    return records, rois


def sequence_metrics(records: list[dict], window: int) -> dict:
    start = window - 1  # smoothing needs min_votes frames before it can act
    frames = records[start:]
    bay_ids = list(records[0]["bays"].keys())

    raw = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    smoothed = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    per_bay = {bay_id: {"correct": 0, "total": 0, "tp": 0, "fp": 0, "fn": 0} for bay_id in bay_ids}
    rate_errors = []
    labelled_total = 0

    for record in frames:
        gt_occupied = 0
        labelled = 0
        predicted_occupied = 0
        for bay_id, observation in record["bays"].items():
            label = observation["label"]
            if label is None:
                continue
            labelled += 1
            labelled_total += 1
            gt_occupied += label
            predicted_occupied += int(observation["smoothed"])
            _count(raw, observation["raw"], label)
            _count(smoothed, observation["smoothed"], label)
            entry = per_bay[bay_id]
            entry["total"] += 1
            if bool(observation["smoothed"]) == bool(label):
                entry["correct"] += 1
            if label == 1 and observation["smoothed"]:
                entry["tp"] += 1
            elif label == 0 and observation["smoothed"]:
                entry["fp"] += 1
            elif label == 1 and not observation["smoothed"]:
                entry["fn"] += 1
        if labelled:
            rate_errors.append(abs(predicted_occupied / labelled - gt_occupied / labelled))

    flips = _flip_metrics(records, start, window)
    raw_summary = _summarise(raw)
    smoothed_summary = _summarise(smoothed)
    accuracies = [entry["correct"] / entry["total"] for entry in per_bay.values() if entry["total"]]
    return {
        "frames": len(records),
        "frames_evaluated": len(frames),
        "bays": len(bay_ids),
        "labelled_bay_frames": labelled_total,
        "raw": raw_summary,
        "smoothed": smoothed_summary,
        "frame_occupancy_rate_mae": round(statistics.fmean(rate_errors), 4) if rate_errors else None,
        "per_bay_accuracy": {
            "mean": round(statistics.fmean(accuracies), 4) if accuracies else None,
            "median": round(statistics.median(accuracies), 4) if accuracies else None,
            "min": round(min(accuracies), 4) if accuracies else None,
            "bays_evaluated": len(accuracies),
        },
        "flips": flips,
        "per_bay": per_bay,
    }


def _count(bucket: dict, prediction: bool, label: int) -> None:
    if label == 1 and prediction:
        bucket["tp"] += 1
    elif label == 1 and not prediction:
        bucket["fn"] += 1
    elif label == 0 and prediction:
        bucket["fp"] += 1
    else:
        bucket["tn"] += 1


def _summarise(bucket: dict) -> dict:
    tp, fp, tn, fn = bucket["tp"], bucket["fp"], bucket["tn"], bucket["fn"]
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    empty_recall = tn / (tn + fp) if tn + fp else None
    balanced = None
    if recall is not None and empty_recall is not None:
        balanced = 0.5 * (recall + empty_recall)
    return {
        "accuracy": round((tp + tn) / total, 4) if total else None,
        "balanced_accuracy": round(balanced, 4) if balanced is not None else None,
        "precision_occupied": round(precision, 4) if precision is not None else None,
        "recall_occupied": round(recall, 4) if recall is not None else None,
        "recall_empty": round(empty_recall, 4) if empty_recall is not None else None,
        "f1_occupied": round(2 * precision * recall / (precision + recall), 4)
        if precision and recall else None,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
    }


def _flip_metrics(records: list[dict], start: int, window: int) -> dict:
    raw_flips = raw_transitions = 0
    smoothed_flips = smoothed_transitions = 0
    gt_changes = raw_detected = smoothed_detected = 0

    for index in range(start + 1, len(records)):
        previous, current = records[index - 1]["bays"], records[index]["bays"]
        for bay_id, observation in current.items():
            label = observation["label"]
            previous_label = previous[bay_id]["label"]
            if label is None or previous_label is None:
                continue
            if label != previous_label:
                gt_changes += 1
                raw_detected += int(bool(observation["raw"]) == bool(label))
                horizon = range(index, min(index + window, len(records)))
                smoothed_detected += int(any(
                    bool(records[step]["bays"][bay_id]["smoothed"]) == bool(label)
                    for step in horizon
                ))
                continue
            settled = all(
                records[step]["bays"][bay_id]["label"] == label
                for step in range(max(start, index - window), index + 1)
            )
            if not settled:
                continue  # the smoother is still catching up with a real change
            raw_transitions += 1
            smoothed_transitions += 1
            raw_flips += int(observation["raw"] != previous[bay_id]["raw"])
            smoothed_flips += int(observation["smoothed"] != previous[bay_id]["smoothed"])

    return {
        "raw_false_flip_rate": round(raw_flips / raw_transitions, 4) if raw_transitions else None,
        "smoothed_false_flip_rate": round(smoothed_flips / smoothed_transitions, 4)
        if smoothed_transitions else None,
        "raw_false_flips": raw_flips,
        "smoothed_false_flips": smoothed_flips,
        "stable_bay_transitions": raw_transitions,
        "ground_truth_changes": gt_changes,
        "raw_changes_detected": raw_detected,
        "smoothed_changes_detected": smoothed_detected,
        "smoothed_detection_horizon_frames": window,
    }


def write_per_bay_csv(path: Path, per_sequence: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence", "bay_id", "labelled_frames", "accuracy",
                         "precision_occupied", "recall_occupied"])
        for sequence, metrics in per_sequence.items():
            for bay_id, entry in sorted(metrics["per_bay"].items()):
                if not entry["total"]:
                    continue
                precision = entry["tp"] / (entry["tp"] + entry["fp"]) if entry["tp"] + entry["fp"] else ""
                recall = entry["tp"] / (entry["tp"] + entry["fn"]) if entry["tp"] + entry["fn"] else ""
                writer.writerow([
                    sequence,
                    bay_id,
                    entry["total"],
                    round(entry["correct"] / entry["total"], 4),
                    round(precision, 4) if precision != "" else "",
                    round(recall, 4) if recall != "" else "",
                ])


def _resize_width(image, width: int):
    height, current = image.shape[:2]
    if current <= width:
        return image
    return cv2.resize(image, (width, int(round(height * width / current))),
                      interpolation=cv2.INTER_AREA)


def write_timeline_map(path: Path, records: list[dict], title: str) -> None:
    """Ground truth and prediction as two bay-by-frame occupancy maps."""
    bay_ids = list(records[0]["bays"].keys())
    width, height = len(records), len(bay_ids)
    gt_map = np.full((height, width), 0.5, dtype=np.float32)
    predicted_map = np.full((height, width), 0.5, dtype=np.float32)
    for column, record in enumerate(records):
        for row, bay_id in enumerate(bay_ids):
            observation = record["bays"][bay_id]
            if observation["label"] is not None:
                gt_map[row, column] = 1.0 - observation["label"]
            predicted_map[row, column] = 1.0 - float(observation["smoothed"])

    scale = max(2, 640 // max(width, 1))
    panel_height = height * 4
    panel_width = width * scale
    canvas = np.full((panel_height * 2 + 96, panel_width + 150, 3), 255, dtype=np.uint8)
    for offset, grid in ((30, gt_map), (panel_height + 66, predicted_map)):
        image = cv2.resize((grid * 255).astype(np.uint8), (panel_width, panel_height),
                           interpolation=cv2.INTER_NEAREST)
        canvas[offset:offset + panel_height, 140:140 + panel_width] = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.putText(canvas, "ground truth", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, "bay 1", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"bay {height}", (8, 30 + panel_height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, "predicted", (8, panel_height + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, "bay 1", (8, panel_height + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"bay {height}", (8, panel_height * 2 + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, "frames left to right; dark = occupied", (140, panel_height * 2 + 86),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (140, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def write_examples(records: list[dict], rois, results_dir: Path, sequence: str) -> dict:
    frames_dir = results_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    picks = [0, len(records) // 3, len(records) // 2, len(records) - 1]
    written = []
    for position in picks:
        record = records[position]
        annotated = draw_overlay(record["image"], record["result"], rois)
        name = f"{sequence}_frame_{record['result'].frame_index:03d}.jpg"
        cv2.imwrite(str(frames_dir / name), _resize_width(annotated, 960),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        written.append(str(frames_dir / name))

    timeline_path = results_dir / "timeline_example.csv"
    recorder = TimelineRecorder()
    for record in records:
        recorder.add(record["result"])
    recorder.write_csv(timeline_path)

    video_path = results_dir / "annotated_sequence.mp4"
    height, width = records[0]["image"].shape[:2]
    scale = 720 / width
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0,
                             (720, int(round(height * scale))))
    for record in records:
        writer.write(_resize_width(draw_overlay(record["image"], record["result"], rois), 720))
    writer.release()

    write_timeline_map(results_dir / "timeline_map.png", records, sequence)
    return {"frames": written, "timeline": str(timeline_path), "video": str(video_path),
            "timeline_map": str(results_dir / "timeline_map.png")}


def calibrate_on(camera_data: dict, data_dir: Path, sequence: str,
                 window: int, min_votes: int, hysteresis: float,
                 strong_margin: float = 1.0, model_out: Path | None = None) -> dict:
    rows, labels = collect_calibration(camera_data, data_dir, sequence)
    model = LinearScoreModel.fit(rows, labels, FEATURE_NAMES)
    scores = [model.score(_Vector(values)) for values in rows]
    classifier = ThresholdClassifier.calibrate(scores, labels)
    provenance = {
        "calibration_sequence": sequence,
        "samples": len(labels),
        "positive_rate": round(sum(labels) / len(labels), 4),
        "window": window,
        "min_votes": min_votes,
        "hysteresis": hysteresis,
        "strong_margin": strong_margin,
    }
    if model_out is not None:
        save_detector(model_out, model, classifier, provenance)
    return {"model": model, "classifier": classifier, "provenance": provenance,
            "rows": rows, "labels": labels}


def evaluate_sequences(cameras: dict, data_dir: Path, sequences: list[tuple],
                       calibration: dict, window: int, min_votes: int,
                       hysteresis: float, strong_margin: float = 1.0) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for sequence, camera, role, weather in sequences:
        records, _ = run_sequence(cameras[camera], data_dir, sequence, calibration["model"],
                                  calibration["classifier"], window, min_votes, hysteresis,
                                  strong_margin)
        metrics = sequence_metrics(records, window)
        metrics.update({"camera": camera, "weather": weather, "role": role})
        results[sequence] = metrics
    return results


SECTIONS: dict[str, list[str]] = {
    "same_camera": ["pucpr_2012-09-20_sunny", "pucpr_2012-10-29_sunny"],
    "cross_camera": ["ufpr04_2013-01-17_sunny", "ufpr04_2013-01-20_cloudy",
                     "ufpr04_2013-01-21_sunny", "ufpr05_2013-03-12_cloudy",
                     "ufpr05_2013-04-14_sunny"],
}

#: (calibration sequence, held-out sequences) pairs that calibrate per camera.
PER_CAMERA_CALIBRATION: tuple[tuple[str, list[str]], ...] = (
    ("ufpr04_2013-01-17_sunny", ["ufpr04_2013-01-21_sunny"]),
    ("ufpr05_2013-04-14_sunny", ["ufpr05_2013-03-12_cloudy"]),
)


def print_table(title: str, per_sequence: dict[str, dict], aggregate: dict) -> None:
    header = (f"{'sequence':30s} {'bays':>5s} {'acc_raw':>8s} {'acc_sm':>7s} {'bal_sm':>7s} "
              f"{'prec':>7s} {'rec':>7s} {'flip_raw':>9s} {'flip_sm':>8s}")
    print(title)
    print(header)
    print("-" * len(header))
    rows = [(sequence, metrics) for sequence, metrics in per_sequence.items()]
    rows.append(("aggregate", aggregate))
    for name, metrics in rows:
        print(f"{name:30s} {metrics['bays']:5d} "
              f"{_fmt(metrics['raw']['accuracy']):>8s} "
              f"{_fmt(metrics['smoothed']['accuracy']):>7s} "
              f"{_fmt(metrics['smoothed']['balanced_accuracy']):>7s} "
              f"{_fmt(metrics['smoothed']['precision_occupied']):>7s} "
              f"{_fmt(metrics['smoothed']['recall_occupied']):>7s} "
              f"{_fmt(metrics['flips']['raw_false_flip_rate'], 5):>9s} "
              f"{_fmt(metrics['flips']['smoothed_false_flip_rate'], 5):>8s}")
    print()


def _fmt(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-votes", type=int, default=3)
    parser.add_argument("--hysteresis", type=float, default=0.1)
    parser.add_argument("--strong-margin", type=float, default=0.5)
    parser.add_argument("--skip-examples", action="store_true")
    args = parser.parse_args(argv)

    cameras: dict[str, dict] = {}
    by_name: dict[str, tuple[str, str, str, str]] = {}
    for camera_dir in sorted(path for path in args.data_dir.iterdir() if path.is_dir()):
        if not (camera_dir / "rois.json").exists():
            continue
        cameras[camera_dir.name] = load_camera(args.data_dir, camera_dir.name)
        for sequence, payload in cameras[camera_dir.name]["ground_truth"]["sequences"].items():
            by_name[sequence] = (sequence, camera_dir.name, payload["role"], payload["weather"])

    calibration_sequences = [name for name, entry in by_name.items() if entry[2] == "calibration"]
    if len(calibration_sequences) != 1:
        raise SystemExit(f"expected exactly one calibration sequence, found {len(calibration_sequences)}")
    primary_sequence = calibration_sequences[0]
    primary_camera = by_name[primary_sequence][1]

    calibration = calibrate_on(cameras[primary_camera], args.data_dir, primary_sequence,
                               args.window, args.min_votes, args.hysteresis,
                               args.strong_margin, model_out=args.model_out)
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(
        json.dumps({"feature_names": list(FEATURE_NAMES),
                    "rows": calibration["rows"], "labels": calibration["labels"]}) + "\n",
        encoding="utf-8")
    print(f"calibrated on {primary_sequence}: {len(calibration['labels'])} labelled bay-frames, "
          f"threshold={calibration['classifier'].threshold:.4f} "
          f"polarity={calibration['classifier'].polarity} "
          f"scale={calibration['classifier'].scale:.4f}")
    print(f"detector written to {args.model_out}")
    print()

    sections: dict[str, dict] = {}
    for section, sequence_names in SECTIONS.items():
        sequence_entries = [by_name[name] for name in sequence_names if name in by_name]
        per_sequence = evaluate_sequences(cameras, args.data_dir, sequence_entries, calibration,
                                          args.window, args.min_votes, args.hysteresis,
                                          args.strong_margin)
        aggregate = _aggregate(per_sequence)
        sections[section] = {"sequences": per_sequence, "aggregate": aggregate}
        print_table(f"{section}:", per_sequence, aggregate)

    per_camera: list[dict] = []
    for calibration_name, evaluation_names in PER_CAMERA_CALIBRATION:
        if calibration_name not in by_name:
            continue
        camera = by_name[calibration_name][1]
        fitted = calibrate_on(cameras[camera], args.data_dir, calibration_name,
                              args.window, args.min_votes, args.hysteresis, args.strong_margin)
        entries = [by_name[name] for name in evaluation_names if name in by_name]
        per_sequence = evaluate_sequences(cameras, args.data_dir, entries, fitted,
                                          args.window, args.min_votes, args.hysteresis,
                                          args.strong_margin)
        aggregate = _aggregate(per_sequence)
        per_camera.append({
            "calibration_sequence": calibration_name,
            "classifier": fitted["classifier"].to_dict(),
            "provenance": fitted["provenance"],
            "sequences": per_sequence,
            "aggregate": aggregate,
        })
        print_table(f"per-camera calibration on {calibration_name}:", per_sequence, aggregate)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    examples: dict = {}
    if not args.skip_examples:
        example_sequence = SECTIONS["same_camera"][0]
        if example_sequence not in by_name:
            example_sequence = next(iter(by_name))
        example_camera = by_name[example_sequence][1]
        records, rois = run_sequence(cameras[example_camera], args.data_dir, example_sequence,
                                     calibration["model"], calibration["classifier"],
                                     args.window, args.min_votes, args.hysteresis,
                                     args.strong_margin)
        examples = write_examples(records, rois, args.results_dir, example_sequence)
        examples["sequence"] = example_sequence
        print(f"examples written for {example_sequence}: {examples['video']}")

    payload = {
        "calibration": calibration["provenance"],
        "classifier": calibration["classifier"].to_dict(),
        "model": calibration["model"].to_dict(),
        "window": args.window,
        "min_votes": args.min_votes,
        "hysteresis": args.hysteresis,
        "strong_margin": args.strong_margin,
        "sections": sections,
        "per_camera_calibration": per_camera,
        "examples": examples,
        "data": {
            "source": "PKLot (CC BY 4.0), Hugging Face mirror dronefreak/PKLot",
            "frames_used": sum(len(cameras[camera]["ground_truth"]["sequences"][name]["frames"])
                               for name, (_, camera, _, _) in by_name.items()),
            "sequences": sorted(by_name),
        },
    }
    (args.results_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                   encoding="utf-8")
    write_per_bay_csv(args.results_dir / "per_bay_metrics.csv",
                      sections["same_camera"]["sequences"])
    print(f"metrics written to {args.results_dir / 'metrics.json'}")
    return 0


class _Vector:
    """Feature row adapter exposing the attribute interface the model expects."""

    def __init__(self, values: Sequence[float], names: Sequence[str] = FEATURE_NAMES) -> None:
        if len(values) != len(names):
            raise ValueError(f"expected {len(names)} features, got {len(values)}")
        for name, value in zip(names, values):
            setattr(self, name, float(value))

    def as_vector(self, names: Sequence[str] = FEATURE_NAMES) -> list[float]:
        return [float(getattr(self, name)) for name in names]


def _aggregate(per_sequence: dict[str, dict]) -> dict:
    totals_raw = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    totals_smoothed = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    flips = {"raw": 0, "smoothed": 0, "transitions": 0, "changes": 0,
             "raw_detected": 0, "smoothed_detected": 0}
    for metrics in per_sequence.values():
        for key in totals_raw:
            totals_raw[key] += metrics["raw"][_bucket_key(key)]
            totals_smoothed[key] += metrics["smoothed"][_bucket_key(key)]
        flips["raw"] += metrics["flips"]["raw_false_flips"]
        flips["smoothed"] += metrics["flips"]["smoothed_false_flips"]
        flips["transitions"] += metrics["flips"]["stable_bay_transitions"]
        flips["changes"] += metrics["flips"]["ground_truth_changes"]
        flips["raw_detected"] += metrics["flips"]["raw_changes_detected"]
        flips["smoothed_detected"] += metrics["flips"]["smoothed_changes_detected"]
    return {
        "sequences": len(per_sequence),
        "bays": sum(metrics["bays"] for metrics in per_sequence.values()),
        "labelled_bay_frames": sum(metrics["labelled_bay_frames"]
                                   for metrics in per_sequence.values()),
        "raw": _summarise(totals_raw),
        "smoothed": _summarise(totals_smoothed),
        "flips": {
            "raw_false_flip_rate": round(flips["raw"] / flips["transitions"], 5)
            if flips["transitions"] else None,
            "smoothed_false_flip_rate": round(flips["smoothed"] / flips["transitions"], 5)
            if flips["transitions"] else None,
            "raw_false_flips": flips["raw"],
            "smoothed_false_flips": flips["smoothed"],
            "stable_bay_transitions": flips["transitions"],
            "ground_truth_changes": flips["changes"],
            "raw_changes_detected": flips["raw_detected"],
            "smoothed_changes_detected": flips["smoothed_detected"],
        },
    }


def _bucket_key(key: str) -> str:
    return {"tp": "true_positive", "fp": "false_positive",
            "tn": "true_negative", "fn": "false_negative"}[key]


if __name__ == "__main__":
    raise SystemExit(main())

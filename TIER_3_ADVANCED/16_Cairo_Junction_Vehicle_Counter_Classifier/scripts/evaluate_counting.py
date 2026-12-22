"""Measure counting accuracy on the reconstructed BMD-45 clips.

The clips come from ``scripts/build_clips.py``: real BMD-45 frames as
backgrounds, real BMD-45 vehicle crops as the moving vehicles, synthetic
straight-line motion. ``data/annotations/bmd45_clips.json`` records every
vehicle's class, size and the frame at which its centroid crosses the line, so
ground truth is exact by construction.

Two configurations are measured on the same clips:

* ``baseline`` - the detector, tracker and counter settings of the previous
  release (min_area 60, no extrapolated crossings).
* ``improved`` - the settings this release ships (min_area 45, crossings
  projected forward up to 12 frames for tracks that stop short of the line).

The parameter choice was made on the tuning split (clips 00-03); the held-out
split (clips 04-07) and the pooled result are reported separately, so the
improvement is visible on clips the parameters were not chosen on.

A counted event is a true positive when a ground-truth crossing falls within
``--tolerance`` frames of it, otherwise a false positive; an annotation with no
counted event nearby is a missed crossing.

Usage::

    python scripts/evaluate_counting.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vehicle_counter.detector import DetectorConfig  # noqa: E402
from vehicle_counter.pipeline import PipelineConfig, VideoProcessor  # noqa: E402
from vehicle_counter.tracker import TrackerConfig  # noqa: E402

GT_PATH = PROJECT_ROOT / "data" / "annotations" / "bmd45_clips.json"
CLIP_DIR = PROJECT_ROOT / "data" / "input" / "bmd45" / "clips"
RESULTS_JSON = PROJECT_ROOT / "docs" / "results" / "counting_metrics.json"
RESULTS_MD = PROJECT_ROOT / "docs" / "results" / "counting_metrics.md"
TUNING_CLIPS = ("clip_00", "clip_01", "clip_02", "clip_03")

CONFIGURATIONS: Dict[str, Dict[str, object]] = {
    "baseline": {
        "detector": {"min_area": 60},
        "pipeline": {"extrapolate_frames": 0},
        "description": "previous release: min_area 60, no extrapolated crossings",
    },
    "improved": {
        "detector": {"min_area": 45},
        "pipeline": {"extrapolate_frames": 12},
        "description": "this release: min_area 45, crossings projected up to 12 frames",
    },
}


def match_events(
    predicted: Sequence[int], expected: Sequence[int], tolerance: int
) -> Tuple[int, List[int], List[int]]:
    """Greedy one-to-one matching of predicted frames to annotated frames."""
    used = [False] * len(expected)
    true_positives = 0
    false_positives: List[int] = []
    for frame in sorted(predicted):
        best = None
        best_gap = tolerance + 1
        for index, target in enumerate(expected):
            if used[index]:
                continue
            gap = abs(frame - target)
            if gap <= tolerance and gap < best_gap:
                best, best_gap = index, gap
        if best is None:
            false_positives.append(frame)
        else:
            used[best] = True
            true_positives += 1
    missed = [target for index, target in enumerate(expected) if not used[index]]
    return true_positives, false_positives, missed


def require_clips(clips) -> None:
    """Fail with the command that fetches the clips, not a bare path error."""
    missing = [str(CLIP_DIR / str(clip["file"])) for clip in clips
               if not (CLIP_DIR / str(clip["file"])).is_file()]
    if missing:
        raise SystemExit(
            "the BMD-45 clips are not present; fetch them first:\n"
            "  python scripts/fetch_bmd45.py --frames 48\n"
            f"missing: {missing[0]}"
        )


def run_clip(clip: Dict[str, object], config: Dict[str, object], tolerance: int) -> Dict[str, object]:
    pipeline_config = PipelineConfig(
        draw=False,
        direction="up",
        line_fraction=float(clip["line_fraction"]),
        detector=DetectorConfig(**config["detector"]),
        tracker=TrackerConfig(),
        **config["pipeline"],
    )
    summary = VideoProcessor(pipeline_config).process(str(CLIP_DIR / str(clip["file"])))
    predicted = [int(event["frame"]) for event in summary["events"]]
    tp, fp, missed = match_events(predicted, clip["crossing_frames"], tolerance)
    return {
        "clip": clip["name"],
        "background": clip["background"],
        "frames": None,
        "annotated": int(clip["annotated"]),
        "counted": int(summary["total_crossings"]),
        "true_positives": tp,
        "false_positives": len(fp),
        "missed": len(missed),
        "false_positive_frames": fp,
        "missed_frames": missed,
        "extrapolated": sum(1 for event in summary["events"] if event.get("extrapolated")),
    }


def summarise(rows: Sequence[Dict[str, object]], tolerance: int) -> Dict[str, object]:
    tp = sum(row["true_positives"] for row in rows)
    fp = sum(row["false_positives"] for row in rows)
    missed = sum(row["missed"] for row in rows)
    annotated = sum(row["annotated"] for row in rows)
    counted = sum(row["counted"] for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / annotated if annotated else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "clips": len(rows),
        "annotated": annotated,
        "counted": counted,
        "true_positives": tp,
        "false_positives": fp,
        "missed": missed,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tolerance_frames": tolerance,
    }


def write_markdown(payload: Dict[str, object]) -> None:
    lines: List[str] = []
    lines.append("# Counting accuracy on the reconstructed BMD-45 clips")
    lines.append("")
    lines.append(
        "Generated by `scripts/evaluate_counting.py`. Every number here is produced by "
        "that script from `data/annotations/bmd45_clips.json`."
    )
    lines.append("")
    for name, result in payload["configurations"].items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(result["description"])
        lines.append("")
        lines.append("| clip | annotated | counted | TP | FP | missed |")
        lines.append("| ---- | --------- | ------- | -- | -- | ------ |")
        for row in result["clips"]:
            lines.append(
                f"| {row['clip']} | {row['annotated']} | {row['counted']} | "
                f"{row['true_positives']} | {row['false_positives']} | {row['missed']} |"
            )
        lines.append("")
        lines.append("| split | clips | annotated | TP | FP | missed | precision | recall | F1 |")
        lines.append("| ----- | ----- | --------- | -- | -- | ------ | --------- | ------ | -- |")
        for split, summary in result["splits"].items():
            lines.append(
                f"| {split} | {summary['clips']} | {summary['annotated']} | "
                f"{summary['true_positives']} | {summary['false_positives']} | {summary['missed']} | "
                f"{summary['precision']:.3f} | {summary['recall']:.3f} | {summary['f1']:.3f} |"
            )
        lines.append("")
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=int, default=5)
    args = parser.parse_args()

    if not GT_PATH.exists():
        raise SystemExit(f"ground truth missing: {GT_PATH} (run scripts/build_clips.py)")
    ground_truth = json.loads(GT_PATH.read_text(encoding="utf-8"))
    clips = ground_truth["clips"]
    require_clips(clips)

    payload: Dict[str, object] = {
        "benchmark": ground_truth["benchmark"],
        "dataset": ground_truth["dataset"],
        "dataset_url": ground_truth["dataset_url"],
        "licence": ground_truth["licence"],
        "licence_url": ground_truth["licence_url"],
        "attribution": ground_truth["attribution"],
        "construction": ground_truth["construction"],
        "tolerance_frames": args.tolerance,
        "tuning_clips": list(TUNING_CLIPS),
        "configurations": {},
    }

    for name, config in CONFIGURATIONS.items():
        rows = [run_clip(clip, config, args.tolerance) for clip in clips]
        tuning = [row for row in rows if row["clip"] in TUNING_CLIPS]
        held_out = [row for row in rows if row["clip"] not in TUNING_CLIPS]
        payload["configurations"][name] = {
            "description": config["description"],
            "settings": {"detector": config["detector"], "pipeline": config["pipeline"]},
            "clips": rows,
            "splits": {
                "tuning (clips 00-03)": summarise(tuning, args.tolerance),
                "held-out (clips 04-07)": summarise(held_out, args.tolerance),
                "all clips": summarise(rows, args.tolerance),
            },
        }
        all_clips = payload["configurations"][name]["splits"]["all clips"]
        print(
            f"{name}: TP {all_clips['true_positives']} FP {all_clips['false_positives']} "
            f"missed {all_clips['missed']} of {all_clips['annotated']} "
            f"-> precision {all_clips['precision']:.3f} recall {all_clips['recall']:.3f}"
        )

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload)
    print(f"wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)}")
    print(f"wrote {RESULTS_MD.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

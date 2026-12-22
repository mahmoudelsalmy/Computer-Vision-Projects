"""Select the vehicle score threshold on dev frames, report it on test frames.

``benchmark_vehicles.py`` reports every run at ``vehicle_edges.SCORE_THRESHOLD``,
which was itself chosen on the same synthetic frames it reports, so the reported
operating point is selected on its own evaluation set. This script separates the
two: the threshold is swept on frames drawn from a dev seed, the best F1 on those
frames is fixed, and the fixed threshold is then reported on frames drawn from a
different seed that the sweep never saw. The default threshold is reported on the
same test frames for comparison.

Usage::

    python scripts/tune_vehicle_threshold.py --frames 200 \
        --dev-seed 7 --test-seed 20261220 \
        --report-path docs/results/vehicle_threshold_protocol.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import benchmark_vehicles as bench  # noqa: E402
from vehicle_edges import SCORE_THRESHOLD, detect_vehicle_edges  # noqa: E402

DEFAULT_THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65)


def score_frames(frames: int, seed: int, threshold: float) -> dict:
    """Precision, recall and F1 of the vehicle stage over the synthetic runs."""
    true_positives = predictions = ground_truth_total = 0
    for run in bench.RUNS:
        rng = np.random.default_rng(seed + bench.RUN_SEED_OFFSET.get(run, 0))
        for _ in range(frames):
            scene = bench.sample_traffic_scene(rng, run)
            frame = bench.render_traffic_scene(rng, scene)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detection = detect_vehicle_edges(gray, score_threshold=threshold)
            matches = bench.match_detections(scene.boxes, detection.boxes, detection.scores)
            true_positives += len(matches)
            predictions += len(detection.boxes)
            ground_truth_total += len(scene.boxes)
    precision = true_positives / predictions if predictions else 0.0
    recall = true_positives / ground_truth_total if ground_truth_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "true_positives": true_positives,
        "predictions": predictions,
        "ground_truth": ground_truth_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def select_threshold(rows: Sequence[dict]) -> dict:
    """Return the row with the best F1, breaking ties toward the higher threshold.

    A higher threshold is the safer tie-break: it fires less often on a frame with
    no vehicle, which is the failure that matters for a counting pipeline.
    """
    if not rows:
        raise ValueError("no sweep rows to select from")
    return max(rows, key=lambda row: (row["f1"], row["threshold"]))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=200, help="frames per run")
    parser.add_argument("--dev-seed", type=int, default=7)
    parser.add_argument("--test-seed", type=int, default=20261220)
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--report-path", type=Path,
                        default=PROJECT_ROOT / "docs" / "results" / "vehicle_threshold_protocol.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    dev_rows = [score_frames(args.frames, args.dev_seed, float(t)) for t in args.thresholds]
    selected = select_threshold(dev_rows)
    test_selected = score_frames(args.frames, args.test_seed, selected["threshold"])
    test_default = score_frames(args.frames, args.test_seed, SCORE_THRESHOLD)

    report = {
        "protocol": "threshold selected on dev-seed frames, reported on disjoint test-seed frames",
        "frames_per_run": args.frames,
        "runs": list(bench.RUNS),
        "dev_seed": args.dev_seed,
        "test_seed": args.test_seed,
        "module_default_threshold": SCORE_THRESHOLD,
        "dev_sweep": dev_rows,
        "selected_threshold": selected["threshold"],
        "test_at_selected": test_selected,
        "test_at_default": test_default,
        "note": "Synthetic scenes only; no real-road measurement.",
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{'threshold':>9} {'precision':>9} {'recall':>7} {'f1':>6}  (dev seed {args.dev_seed})")
    for row in dev_rows:
        print(f"{row['threshold']:>9.2f} {row['precision']:>9.4f} {row['recall']:>7.4f} {row['f1']:>6.4f}")
    print(f"\nselected threshold {selected['threshold']:.2f} on dev frames")
    print(f"test seed {args.test_seed}: selected {test_selected['precision']:.4f} / "
          f"{test_selected['recall']:.4f} / {test_selected['f1']:.4f} (P/R/F1), "
          f"default {SCORE_THRESHOLD:.2f}: {test_default['precision']:.4f} / "
          f"{test_default['recall']:.4f} / {test_default['f1']:.4f}")
    print(f"report written to {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

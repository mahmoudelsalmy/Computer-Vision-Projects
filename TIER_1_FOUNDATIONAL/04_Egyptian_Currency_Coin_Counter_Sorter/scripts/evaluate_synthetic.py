"""Evaluate the pipeline on synthetic scenes with exact ground truth.

The public photos carry no scale reference and only three denominations, so they
cannot measure absolute value error. This benchmark renders scenes where every
coin's diameter, position and denomination are known, which gives a clean
measurement of the pipeline's geometry.

The scenes are deliberately controlled: fronto-parallel circles on a wood-like
background, with metal colour, lighting gradient, embossed marks, blur, sensor
noise and vignetting. They are not a model of real photographs.

Usage:
    python scripts/evaluate_synthetic.py --scenes 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from coin_counter.assignment import assign_denomination  # noqa: E402
from coin_counter.config import load_denominations  # noqa: E402
from coin_counter.counter import annotate, count_coins  # noqa: E402
from coin_counter.detection import DetectionParams  # noqa: E402
from metrics import aggregate, aggregate_diameter, match_by_center  # noqa: E402
from synthetic import render_scene  # noqa: E402


def scene_record(
    image: np.ndarray,
    truth: Sequence[Dict],
    denominations,
    params: DetectionParams,
    mm_per_px: float,
) -> Tuple[Dict, Dict]:
    result = count_coins(image, mm_per_px, denominations, params)
    # The scored diameter is the one the pipeline reports (``DetectedCoin.diameter_mm``),
    # which uses the sub-pixel radius when the edge fit succeeded. The integer
    # radius is kept only for the centre-in-box matching below.
    predictions = [
        {
            "x": coin.circle.x,
            "y": coin.circle.y,
            "radius_px": coin.circle.radius,
            "diameter_mm": coin.diameter_mm,
        }
        for coin in result.coins
    ]
    boxes = [
        {
            "x": item["x"],
            "y": item["y"],
            "box": (
                item["x"] - item["radius_px"],
                item["y"] - item["radius_px"],
                2 * item["radius_px"],
                2 * item["radius_px"],
            ),
            "label": item["label"],
        }
        for item in truth
    ]
    pairs, false_positives, false_negatives = match_by_center(predictions, boxes)
    gt_value = sum(denominations[item["label"]].value for item in truth)

    errors, correct, unassigned, predicted = [], 0, 0, 0.0
    for index, truth_index in pairs:
        measured = predictions[index]["diameter_mm"]
        nominal = denominations[boxes[truth_index]["label"]].diameter_mm
        assignment = assign_denomination(measured, denominations)
        errors.append(measured - nominal)
        predicted += assignment.value
        if assignment.label is None:
            unassigned += 1
        elif assignment.label == boxes[truth_index]["label"]:
            correct += 1

    block = {
        "diameter_errors_mm": [round(e, 3) for e in errors],
        "label_correct": correct,
        "label_evaluated": len(pairs),
        "unassigned": unassigned,
        "predicted_value": round(predicted, 2),
        "value_error": round(predicted - gt_value, 2),
        "value_relative_error": round((predicted - gt_value) / gt_value, 4)
        if gt_value > 0
        else 0.0,
    }
    record = {
        "gt_coins": len(truth),
        "detected": len(predictions),
        "tp": len(pairs),
        "fp": len(false_positives),
        "fn": len(false_negatives),
        "gt_value": round(gt_value, 2),
        "box_scale": block,
        "fitted_scale": block,
    }
    return record, {"image": image, "result": result}


def evaluate(
    scenes: int,
    seed: int,
    denominations,
    params: DetectionParams,
    mm_per_px: float,
    scale_error: float,
    examples: Path | None,
    example_count: int,
) -> Dict:
    records: List[Dict] = []
    saved = 0
    for index in range(scenes):
        rng = np.random.default_rng(seed + index)
        image, truth = render_scene(
            denominations, mm_per_px * (1.0 + scale_error), rng, size=(640, 640)
        )
        record, debug = scene_record(
            image, truth, denominations, params, mm_per_px * (1.0 + scale_error)
        )
        record["scene"] = index
        records.append(record)
        if examples and saved < example_count:
            examples.mkdir(parents=True, exist_ok=True)
            target = examples / f"synthetic_scene{index:02d}.jpg"
            cv2.imwrite(
                str(target),
                annotate(debug["image"], debug["result"], scale=1.0),
                [int(cv2.IMWRITE_JPEG_QUALITY), 82],
            )
            saved += 1
    return {
        "scenes": scenes,
        "seed": seed,
        "coins_per_scene": 6,
        "scale_error": scale_error,
        "detection": aggregate(records, "box_scale"),
        "diameter": aggregate_diameter(records, "box_scale"),
        "records": records,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "data" / "coin_sizes.json"))
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--param2", type=float, default=35)
    parser.add_argument("--min-dist", type=float, default=110)
    parser.add_argument("--min-radius", type=int, default=35)
    parser.add_argument("--max-radius", type=int, default=110)
    parser.add_argument("--blur", type=int, default=5)
    parser.add_argument("--dp", type=float, default=1.5)
    parser.add_argument("--mm-per-pixel", type=float, default=0.2)
    parser.add_argument(
        "--examples",
        default=str(PROJECT_ROOT / "docs" / "results"),
        help="directory for annotated examples (empty string to skip)",
    )
    parser.add_argument(
        "--out", default=str(PROJECT_ROOT / "docs" / "results" / "metrics_synthetic.json")
    )
    args = parser.parse_args(argv)

    denominations = load_denominations(args.config)
    params = DetectionParams(
        param2=args.param2,
        min_dist=args.min_dist,
        min_radius=args.min_radius,
        max_radius=args.max_radius,
        blur_ksize=args.blur,
        dp=args.dp,
    )
    examples = Path(args.examples) if args.examples else None

    output = {
        "renderer": "scripts/synthetic.py",
        "matching": "detected centre inside the ground-truth box",
        "params": {
            "param1": params.param1,
            "param2": params.param2,
            "dp": params.dp,
            "min_dist": params.min_dist,
            "min_radius": params.min_radius,
            "max_radius": params.max_radius,
            "blur_ksize": params.blur_ksize,
        },
        "conditions": {},
    }
    for scale_error in (0.0, 0.02):
        outcome = evaluate(
            args.scenes,
            args.seed,
            denominations,
            params,
            args.mm_per_pixel,
            scale_error,
            examples if scale_error == 0.0 else None,
            3,
        )
        output["conditions"][f"scale_error_{scale_error:+.0%}"] = outcome
        detection = outcome["detection"]
        diameter = outcome["diameter"]
        print(
            f"scale error {scale_error:+.0%}: scenes={outcome['scenes']} "
            f"gt={detection['gt_coins']} P={detection['precision']:.3f} "
            f"R={detection['recall']:.3f} F1={detection['f1']:.3f}"
        )
        print(
            f"  d_MAE={diameter['diameter_mae_mm']} mm bias={diameter['diameter_bias_mm']} mm "
            f"label_acc={diameter['denomination_accuracy']} "
            f"unassigned={diameter['unassigned_fraction']} "
            f"value_MAE={detection['value_mae_per_image']} "
            f"value_rel={detection['value_mean_abs_relative_error']}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Detection matching and metric aggregation shared by the evaluation scripts."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def match_by_center(
    predictions: Sequence[Dict],
    truths: Sequence[Dict],
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Match detections to coins by location: the detected centre must be in the box.

    This is the detection criterion used throughout. It isolates localisation from
    sizing, which matters here because the public photos show coins at an angle
    and a circle cannot cover an ellipse well; an IoU criterion would report the
    ellipse mismatch as a detection failure.

    Greedy nearest-first, one detection and one coin each.
    """
    candidates = []
    for index, prediction in enumerate(predictions):
        for truth_index, truth in enumerate(truths):
            x, y, width, height = truth["box"]
            if x <= prediction["x"] <= x + width and y <= prediction["y"] <= y + height:
                distance = math.hypot(
                    prediction["x"] - truth["x"], prediction["y"] - truth["y"]
                )
                candidates.append((distance, index, truth_index))
    candidates.sort()

    used_predictions, used_truths, pairs = set(), set(), []
    for _, index, truth_index in candidates:
        if index in used_predictions or truth_index in used_truths:
            continue
        used_predictions.add(index)
        used_truths.add(truth_index)
        pairs.append((index, truth_index))

    false_positives = [i for i in range(len(predictions)) if i not in used_predictions]
    false_negatives = [j for j in range(len(truths)) if j not in used_truths]
    return pairs, false_positives, false_negatives


def precision_recall_f1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def aggregate(records: Sequence[Dict], value_key: str) -> Dict:
    """Aggregate detection counts and the value error stored under ``value_key``."""
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    gt_coins = sum(r["gt_coins"] for r in records)
    detected = sum(r["detected"] for r in records)
    prf = precision_recall_f1(tp, fp, fn)
    value_errors = [abs(r[value_key]["value_error"]) for r in records]
    relative_errors = [
        abs(r[value_key]["value_relative_error"]) for r in records if r["gt_value"] > 0
    ]
    signed_relative = [
        r[value_key]["value_relative_error"] for r in records if r["gt_value"] > 0
    ]
    return {
        "images": len(records),
        "gt_coins": gt_coins,
        "detected": detected,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prf["precision"], 4),
        "recall": round(prf["recall"], 4),
        "f1": round(prf["f1"], 4),
        "gt_total_value": round(sum(r["gt_value"] for r in records), 2),
        "predicted_total_value": round(sum(r[value_key]["predicted_value"] for r in records), 2),
        "value_mae_per_image": round(sum(value_errors) / len(value_errors), 3)
        if value_errors
        else None,
        "value_mean_abs_relative_error": round(sum(relative_errors) / len(relative_errors), 4)
        if relative_errors
        else None,
        "value_mean_signed_relative_error": round(sum(signed_relative) / len(signed_relative), 4)
        if signed_relative
        else None,
    }


def aggregate_diameter(records: Sequence[Dict], key: str) -> Dict:
    """Aggregate the diameter/denomination block stored under ``key``."""
    errors = [e for r in records for e in r[key]["diameter_errors_mm"]]
    correct = sum(r[key]["label_correct"] for r in records)
    evaluated = sum(r[key]["label_evaluated"] for r in records)
    unassigned = sum(r[key]["unassigned"] for r in records)
    gt_coins = sum(r["gt_coins"] for r in records)
    if not errors:
        return {"evaluated": 0}
    absolute = [abs(e) for e in errors]
    return {
        "evaluated": evaluated,
        "diameter_mae_mm": round(sum(absolute) / len(absolute), 3),
        "diameter_median_abs_mm": round(_percentile(absolute, 0.5), 3),
        "diameter_p90_abs_mm": round(_percentile(absolute, 0.9), 3),
        "diameter_bias_mm": round(sum(errors) / len(errors), 3),
        "denomination_correct": correct,
        "denomination_accuracy": round(correct / evaluated, 4) if evaluated else None,
        "denomination_accuracy_all_gt": round(correct / gt_coins, 4) if gt_coins else None,
        "unassigned": unassigned,
        "unassigned_fraction": round(unassigned / evaluated, 4) if evaluated else None,
    }

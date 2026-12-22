"""Evaluate the pipeline on the public Egyptian coin dataset.

The dataset (osamaomargaweesh/egyptian-coins on Kaggle) is a Roboflow COCO
export: 99 images, 42 distinct source photos each augmented three times, with
bounding boxes for 25 piastres, 50 piastres and 1 pound coins scattered on a
table. Nothing in it gives an absolute scale, so two protocols are reported:

* ``box_scale``: per-image mm/pixel from the annotation boxes (median of box size
  divided by nominal diameter). This is what a reference object would give if the
  annotations were the reference, so it includes any bias between a box and the
  coin it surrounds.
* ``fitted_scale``: per-image mm/pixel by least squares over the matched pairs.
  This removes the absolute scale from the measurement and leaves only the noise
  in the diameters, which is what the denomination assignment actually depends on.

Detection is matched by location (the detected centre must fall inside the coin's
box), which keeps localisation separate from sizing.

Usage:
    python scripts/evaluate_public.py --data-dir data/raw/osama --split valid --split test
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from coin_counter.assignment import assign_denomination  # noqa: E402
from coin_counter.config import load_denominations  # noqa: E402
from coin_counter.counter import annotate, count_coins  # noqa: E402
from coin_counter.detection import DEFAULT_PARAMS, DetectionParams, read_image  # noqa: E402
from metrics import aggregate, aggregate_diameter, match_by_center  # noqa: E402

# COCO class name in the dataset -> label in data/coin_sizes.json
CLASS_MAP = {"quarter": "25piastres", "half": "50piastres", "one": "1pound"}


def load_split(data_dir: Path, split: str) -> List[Dict]:
    """Return one record per image: file path and its ground-truth coins."""
    annotation_path = data_dir / split / "_annotations.coco.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"annotations not found at {annotation_path}. Run scripts/fetch_data.py first."
        )
    with annotation_path.open(encoding="utf-8") as handle:
        coco = json.load(handle)

    categories = {c["id"]: c["name"] for c in coco["categories"]}
    by_image: Dict[int, List[Dict]] = {image["id"]: [] for image in coco["images"]}
    for annotation in coco["annotations"]:
        label = CLASS_MAP.get(categories[annotation["category_id"]])
        if label is None:
            continue
        x, y, width, height = annotation["bbox"]
        by_image[annotation["image_id"]].append(
            {
                "x": x + width / 2.0,
                "y": y + height / 2.0,
                "radius_px": (width + height) / 4.0,
                "box": (x, y, width, height),
                "label": label,
            }
        )

    return [
        {
            "file": data_dir / split / image["file_name"],
            "name": image["file_name"],
            "truth": by_image.get(image["id"], []),
        }
        for image in coco["images"]
    ]


def deduplicate(entries: Sequence[Dict]) -> List[Dict]:
    """Keep the first image of each source photo (the export augments each 3x)."""
    seen, kept = set(), []
    for entry in entries:
        stem = Path(entry["name"]).stem.split("_jpg")[0]
        if stem in seen:
            continue
        seen.add(stem)
        kept.append(entry)
    return kept


def box_scale(truth: Sequence[Dict], denominations) -> float:
    """Per-image mm/pixel from the annotation boxes."""
    ratios = [
        2.0 * item["radius_px"] / denominations[item["label"]].diameter_mm
        for item in truth
        if item["label"] in denominations
    ]
    if not ratios:
        raise ValueError("no usable ground truth to calibrate from")
    return 1.0 / statistics.median(ratios)


def fitted_scale(pairs: Sequence[Tuple[Dict, Dict]], denominations) -> float:
    """Least-squares mm/pixel over matched (detection, coin) pairs."""
    numerator = sum(
        0.5 * prediction["diameter_px"] * denominations[truth["label"]].diameter_mm
        for prediction, truth in pairs
    )
    denominator = 0.5 * sum(prediction["diameter_px"] ** 2 for prediction, _ in pairs)
    if denominator <= 0:
        raise ValueError("cannot fit a scale from zero radii")
    return numerator / denominator


def _diameter_block(
    pairs: Sequence[Tuple[Dict, Dict]],
    scale: float,
    denominations,
    gt_value: float,
) -> Dict:
    errors, correct, evaluated, unassigned, predicted = [], 0, 0, 0, 0.0
    for prediction, truth in pairs:
        measured = prediction["diameter_px"] * scale
        nominal = denominations[truth["label"]].diameter_mm
        assignment = assign_denomination(measured, denominations)
        errors.append(measured - nominal)
        predicted += assignment.value
        evaluated += 1
        if assignment.label is None:
            unassigned += 1
        elif assignment.label == truth["label"]:
            correct += 1
    return {
        "diameter_errors_mm": [round(e, 3) for e in errors],
        "label_correct": correct,
        "label_evaluated": evaluated,
        "unassigned": unassigned,
        "predicted_value": round(predicted, 2),
        "value_error": round(predicted - gt_value, 2),
        "value_relative_error": round((predicted - gt_value) / gt_value, 4)
        if gt_value > 0
        else 0.0,
    }


def evaluate_image(
    image_path: Path,
    truth: Sequence[Dict],
    denominations,
    params: DetectionParams,
) -> Tuple[Dict, Dict]:
    image = read_image(image_path)
    base_scale = box_scale(truth, denominations)
    result = count_coins(image, base_scale, denominations, params)

    predictions = [
        {
            "x": coin.circle.x,
            "y": coin.circle.y,
            "radius_px": coin.circle.radius,
            "diameter_px": coin.circle.diameter_px,
        }
        for coin in result.coins
    ]
    pairs, false_positives, false_negatives = match_by_center(predictions, truth)
    matched = [(predictions[i], truth[j]) for i, j in pairs]
    fit = fitted_scale(matched, denominations) if matched else base_scale
    gt_value = sum(denominations[item["label"]].value for item in truth)

    return (
        {
            "image": image_path.name,
            "gt_coins": len(truth),
            "detected": len(predictions),
            "tp": len(pairs),
            "fp": len(false_positives),
            "fn": len(false_negatives),
            "gt_value": round(gt_value, 2),
            "box_scale_mm_per_px": round(base_scale, 5),
            "fitted_scale_mm_per_px": round(fit, 5),
            "box_scale": _diameter_block(matched, base_scale, denominations, gt_value),
            "fitted_scale": _diameter_block(matched, fit, denominations, gt_value),
        },
        {"image": image, "result": result},
    )


def evaluate_split(
    data_dir: Path,
    split: str,
    denominations,
    params: DetectionParams,
    limit: int | None = None,
    unique: bool = False,
    save_examples: Path | None = None,
    example_count: int = 3,
) -> Dict:
    entries = load_split(data_dir, split)
    if unique:
        entries = deduplicate(entries)
    if limit:
        entries = entries[:limit]

    records, saved = [], 0
    for entry in entries:
        record, debug = evaluate_image(entry["file"], entry["truth"], denominations, params)
        record["split"] = split
        records.append(record)
        if save_examples and saved < example_count:
            save_examples.mkdir(parents=True, exist_ok=True)
            annotated = annotate(debug["image"], debug["result"], scale=1.0)
            target = save_examples / f"public_{split}_{Path(entry['name']).stem[:20]}.jpg"
            cv2.imwrite(str(target), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            saved += 1

    return {
        "split": split,
        "detection": aggregate(records, "box_scale"),
        "box_scale": {
            **aggregate_diameter(records, "box_scale"),
            **aggregate(records, "box_scale"),
        },
        "fitted_scale": {
            **aggregate_diameter(records, "fitted_scale"),
            **aggregate(records, "fitted_scale"),
        },
        "records": records,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw" / "osama"))
    parser.add_argument(
        "--split",
        action="append",
        choices=["train", "valid", "test"],
        help="split to evaluate (repeatable, default: valid and test)",
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "data" / "coin_sizes.json"))
    parser.add_argument("--param2", type=float, default=DEFAULT_PARAMS.param2)
    parser.add_argument("--min-dist", type=float, default=DEFAULT_PARAMS.min_dist)
    parser.add_argument("--min-radius", type=int, default=DEFAULT_PARAMS.min_radius)
    parser.add_argument("--max-radius", type=int, default=DEFAULT_PARAMS.max_radius)
    parser.add_argument("--blur", type=int, default=DEFAULT_PARAMS.blur_ksize)
    parser.add_argument("--dp", type=float, default=DEFAULT_PARAMS.dp)
    parser.add_argument("--param1", type=float, default=DEFAULT_PARAMS.param1)
    parser.add_argument(
        "--unique", action="store_true", help="one image per source photo"
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="disable the sub-pixel circle refinement (reproduces the pre-refinement measurement)",
    )
    parser.add_argument(
        "--examples",
        default=str(PROJECT_ROOT / "docs" / "results"),
        help="directory for annotated examples (empty string to skip)",
    )
    parser.add_argument(
        "--out", default=str(PROJECT_ROOT / "docs" / "results" / "metrics_public.json")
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
        param1=args.param1,
        refine_subpixel=not args.no_refine,
    )
    splits = args.split or ["valid", "test"]
    examples = Path(args.examples) if args.examples else None

    output = {
        "dataset": "osamaomargaweesh/egyptian-coins (Roboflow COCO export)",
        "dataset_path": str(Path(args.data_dir)),
        "matching": "detected centre inside the ground-truth box",
        "params": {
            "param1": params.param1,
            "param2": params.param2,
            "dp": params.dp,
            "min_dist": params.min_dist,
            "min_radius": params.min_radius,
            "max_radius": params.max_radius,
            "blur_ksize": params.blur_ksize,
            "refine_subpixel": params.refine_subpixel,
        },
        "splits": {},
    }
    for split in splits:
        outcome = evaluate_split(
            Path(args.data_dir),
            split,
            denominations,
            params,
            limit=args.limit,
            unique=args.unique,
            save_examples=examples,
        )
        output["splits"][split] = outcome
        detection = outcome["detection"]
        box = outcome["box_scale"]
        fitted = outcome["fitted_scale"]
        print(
            f"{split}: images={detection['images']} gt={detection['gt_coins']} "
            f"P={detection['precision']:.3f} R={detection['recall']:.3f} F1={detection['f1']:.3f}"
        )
        print(
            f"  box scale    : d_MAE={box['diameter_mae_mm']} mm "
            f"bias={box['diameter_bias_mm']} mm label_acc={box['denomination_accuracy']} "
            f"unassigned={box['unassigned_fraction']} value_MAE={detection['value_mae_per_image']}"
        )
        print(
            f"  fitted scale : d_MAE={fitted['diameter_mae_mm']} mm "
            f"bias={fitted['diameter_bias_mm']} mm label_acc={fitted['denomination_accuracy']} "
            f"unassigned={fitted['unassigned_fraction']}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

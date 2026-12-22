"""Does coin appearance carry denomination information the diameter misses?

The shipped assignment is diameter-only: nearest nominal diameter within a
tolerance. On the public Egyptian coin photographs that reaches 17 to 24 %
label accuracy, because the measured diameter error is about 3 mm against
denomination gaps of 1 to 2 mm. This script asks whether a second, cheap feature
helps: the mean saturation inside the coin face, which separates brass-plated
50-piastre coins from nickel-plated 25-piastre coins and from the bimetallic
1-pound coin.

It reports three comparisons and commits no change to the shipped pipeline:

* nearest nominal diameter on the test split (the current behaviour),
* nearest centroid on diameter plus saturation, centroids fitted on the
  validation split and scored on the test split,
* leave-one-out over every matched coin, refitting the centroids each fold,
  which uses the whole set instead of the 25-coin test split.

The dataset is small: 99 images are 42 source photographs augmented three times,
and after matching there are 83 coins. Every number here carries that caveat and
none of them justifies changing the shipped assignment yet.

Usage:
    python scripts/analyse_appearance.py --data-dir data/raw/osama \
        --config data/coin_sizes.json --out docs/results/appearance_analysis.json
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

from coin_counter.config import load_denominations  # noqa: E402
from coin_counter.counter import count_coins  # noqa: E402
from coin_counter.detection import DEFAULT_PARAMS, read_image  # noqa: E402
from evaluate_public import box_scale, load_split  # noqa: E402

Coin = Tuple[float, float, str]  # diameter_mm, mean saturation, label


def collect(data_dir: Path, split: str, denominations) -> List[Coin]:
    """Match detections to ground-truth coins and record diameter and saturation."""
    coins: List[Coin] = []
    for record in load_split(data_dir, split):
        image = read_image(Path(record["file"]))
        scale = box_scale(record["truth"], denominations)
        result = count_coins(image, scale, denominations, DEFAULT_PARAMS)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        for coin in result.coins:
            x, y, radius = coin.circle.x, coin.circle.y, coin.circle.radius
            matched = None
            for truth in record["truth"]:
                if (x - truth["x"]) ** 2 + (y - truth["y"]) ** 2 <= truth["radius_px"] ** 2:
                    matched = truth
                    break
            if matched is None:
                continue
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.circle(mask, (int(x), int(y)), max(2, int(radius * 0.7)), 255, -1)
            saturation = float(hsv[:, :, 1][mask > 0].mean())
            coins.append((float(coin.diameter_mm), saturation, matched["label"]))
    return coins


def centroids(rows: Sequence[Coin], labels: Sequence[str], use_saturation: bool) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for label in labels:
        points = np.array([[d, s if use_saturation else 0.0] for d, s, lab in rows if lab == label])
        out[label] = points.mean(axis=0) if len(points) else np.zeros(2)
    return out


def predict(point: np.ndarray, table: Dict[str, np.ndarray], labels: Sequence[str]) -> str:
    return min(labels, key=lambda label: float(np.linalg.norm(point - table[label])))


def leave_one_out(rows: Sequence[Coin], labels: Sequence[str], use_saturation: bool) -> float:
    correct = 0
    for index, (diameter, saturation, label) in enumerate(rows):
        rest = list(rows[:index]) + list(rows[index + 1:])
        table = centroids(rest, labels, use_saturation)
        point = np.array([diameter, saturation if use_saturation else 0.0])
        correct += predict(point, table, labels) == label
    return correct / len(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw/osama")
    parser.add_argument("--config", default="data/coin_sizes.json")
    parser.add_argument("--out", default="docs/results/appearance_analysis.json")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    denominations = load_denominations(Path(args.config))
    valid = collect(data_dir, "valid", denominations)
    test = collect(data_dir, "test", denominations)
    if not valid or not test:
        raise SystemExit("no matched coins; run scripts/fetch_data.py first")
    labels = sorted({label for _, _, label in valid})

    nominal = {label: denominations[label].diameter_mm for label in labels}
    diameter_only = float(
        np.mean([min(labels, key=lambda l: abs(nominal[l] - d)) == lab for d, _, lab in test])
    )
    table_two = centroids(valid, labels, True)
    two_feature = float(
        np.mean([predict(np.array([d, s]), table_two, labels) == lab for d, s, lab in test])
    )
    table_sat = centroids(valid, labels, True)
    saturation_only = float(
        np.mean([
            predict(np.array([0.0, s]), {k: np.array([0.0, v[1]]) for k, v in table_sat.items()}, labels) == lab
            for _, s, lab in test
        ])
    )

    all_rows = list(valid) + list(test)
    report = {
        "dataset": "osamaomargaweesh/egyptian-coins (public photographs)",
        "matched_coins": {"valid": len(valid), "test": len(test), "all": len(all_rows)},
        "classes": labels,
        "nominal_diameters_mm": nominal,
        "test_split": {
            "diameter_only_nearest_nominal": round(diameter_only, 4),
            "diameter_and_saturation_nearest_centroid": round(two_feature, 4),
            "saturation_only_nearest_centroid": round(saturation_only, 4),
        },
        "leave_one_out_all_coins": {
            "diameter_only": round(leave_one_out(all_rows, labels, False), 4),
            "diameter_and_saturation": round(leave_one_out(all_rows, labels, True), 4),
        },
        "interpretation": [
            "the shipped diameter-only assignment is the first row of each comparison",
            "saturation is a cheap feature that separates brass, nickel and bimetallic coins",
            "the set is 42 source photographs and 83 matched coins, so the test split is 25 coins and every difference here is a handful of coins",
            "no change to the shipped pipeline is justified by this sample; the analysis is committed so the next step is measurable",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["test_split"], indent=2))
    print(json.dumps(report["leave_one_out_all_coins"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

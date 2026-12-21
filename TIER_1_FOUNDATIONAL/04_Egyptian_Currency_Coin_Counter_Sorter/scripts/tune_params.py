"""Sweep Hough parameters on the training split and report the chosen setting.

The inherited defaults (param2 = 35, min_dist = 35, radius 12-180 px) were chosen
for images where each coin is one well-separated circle. On the public photos they
produce several detections per coin, because a coin's inner relief is a complete
circle too, and the radius range is much wider than the coins occupy.

The sweep runs on the training split only. The results reported in the README come
from the valid and test splits, which the sweep never sees.

Usage:
    python scripts/tune_params.py --data-dir data/raw/osama
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from coin_counter.config import load_denominations  # noqa: E402
from coin_counter.detection import DetectionParams  # noqa: E402
from evaluate_public import evaluate_split  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw" / "osama"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "data" / "coin_sizes.json"))
    parser.add_argument("--param2", type=float, nargs="+", default=[20, 25, 30, 35, 40])
    parser.add_argument("--min-dist", type=float, nargs="+", default=[70, 90, 110, 130])
    parser.add_argument("--blur", type=int, nargs="+", default=[5, 7, 9])
    parser.add_argument("--dp", type=float, nargs="+", default=[1.2, 1.5])
    parser.add_argument("--min-radius", type=int, nargs="+", default=[20, 35])
    parser.add_argument("--max-radius", type=int, default=110)
    parser.add_argument(
        "--out", default=str(PROJECT_ROOT / "docs" / "results" / "param_sweep.json")
    )
    args = parser.parse_args(argv)

    denominations = load_denominations(args.config)
    rows = []
    for param2, min_dist, blur, dp, min_radius in itertools.product(
        args.param2, args.min_dist, args.blur, args.dp, args.min_radius
    ):
        params = DetectionParams(
            param2=param2,
            min_dist=min_dist,
            blur_ksize=blur,
            dp=dp,
            min_radius=min_radius,
            max_radius=args.max_radius,
        )
        outcome = evaluate_split(
            Path(args.data_dir), args.split, denominations, params, unique=True
        )
        detection = outcome["detection"]
        fitted = outcome["fitted_scale"]
        rows.append(
            {
                "param2": param2,
                "min_dist": min_dist,
                "blur_ksize": blur,
                "dp": dp,
                "min_radius": min_radius,
                "max_radius": args.max_radius,
                "precision": detection["precision"],
                "recall": detection["recall"],
                "f1": detection["f1"],
                "diameter_mae_mm": fitted["diameter_mae_mm"],
                "denomination_accuracy": fitted["denomination_accuracy"],
                "value_mae_per_image": fitted["value_mae_per_image"],
            }
        )
        print(
            f"p2={param2:>3} md={min_dist:>4} blur={blur} dp={dp} r0={min_radius:>3} "
            f"P={detection['precision']:.3f} R={detection['recall']:.3f} "
            f"F1={detection['f1']:.3f} d_MAE={fitted['diameter_mae_mm']} "
            f"label_acc={fitted['denomination_accuracy']}"
        )

    best = max(
        rows,
        key=lambda row: (row["f1"], row["denomination_accuracy"] or 0.0),
    )
    payload = {
        "split": args.split,
        "unique_images": True,
        "selection": "highest detection F1, ties broken by fitted-scale denomination accuracy",
        "best": best,
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("best:", best)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

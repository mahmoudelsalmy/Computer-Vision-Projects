"""Score a checkpoint on the held-out training images, full image, as a count.

``src/train.py`` logs crop-level count MAE during training because it is cheap.
That number is a poor guide on its own: a 512x512 crop holds whatever the crop
happened to include, so crop MAE mixes scene difficulty with crop composition,
and a model that predicts the crop mean everywhere scores well on it without
being an estimator at all. This script measures the thing the test split
measures -- whole-image count error on the 40 images held out of the official
training split by ``split_train_val(seed=0)`` -- without ever touching the
official test split.

Usage::

    python scripts/validate_holdout.py docs/results/densitynet_mobilenet_part_A.pt
    python scripts/validate_holdout.py a.pt b.pt --part part_A --val-images 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dataset import list_split, load_image_rgb, load_points, split_train_val  # noqa: E402
from metrics import count_metrics  # noqa: E402
from model import load_model, predict_density_map  # noqa: E402


def holdout_samples(data_root: str, part: str, val_images: int, seed: int):
    """The validation images ``src/train.py`` held out for this seed."""
    samples = list_split(data_root, part, "train_data")
    _, val = split_train_val(samples, val_images=val_images, seed=seed)
    return val


def score_checkpoint(path: str, samples, max_tile: int) -> dict:
    model, config = load_model(path)
    stride = int(config.get("stride", 4))
    predicted, truth = [], []
    for sample in samples:
        image = load_image_rgb(sample.image_path)
        density = predict_density_map(model, image, stride=stride, max_tile=max_tile)
        predicted.append(float(density.sum()))
        truth.append(float(load_points(sample.gt_path).shape[0]))
    metrics = count_metrics(predicted, truth)
    metrics["checkpoint"] = path
    metrics["arch"] = config.get("arch", "scratch")
    metrics["steps_completed"] = config.get("steps_completed")
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--data-root", default="data/input")
    parser.add_argument("--part", default="part_A", choices=["part_A", "part_B"])
    parser.add_argument("--val-images", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tile", type=int, default=512)
    args = parser.parse_args(argv)

    samples = holdout_samples(args.data_root, args.part, args.val_images, args.seed)
    print(
        f"{len(samples)} held-out images from {args.part}/train_data "
        f"(seed {args.seed}), full-image inference, tile {args.max_tile}"
    )
    for path in args.checkpoints:
        metrics = score_checkpoint(path, samples, args.max_tile)
        print(
            f"{path}: MAE {metrics['mae']:.1f} RMSE {metrics['rmse']:.1f} "
            f"r {metrics['pearson_r']:.3f} bias {metrics['mean_bias']:+.1f} "
            f"mean predicted {metrics['mean_pred']:.1f} "
            f"mean true {metrics['mean_true']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

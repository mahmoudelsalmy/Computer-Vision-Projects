"""Command-line entry point: density overlay and optional crowd count.

Two modes:

* Baseline only (default). Runs the classical edge-density proxy, writes a
  heat-map overlay and prints the proxy score. The score is a texture measure,
  not a people count.
* With ``--model``. Runs the trained density-map network, writes an overlay of
  the predicted density and prints the estimated number of people in the frame.

Example::

    python src/main.py data/input/sample.jpg
    python src/main.py data/input/sample.jpg --model models/densitynet_part_A.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from baseline import edge_density_map, edge_density_score, overlay_density
from density import upsample_density
from model import load_model, predict_density_map


def read_image_bgr(path) -> np.ndarray:
    """Read an image, raising a clear error if it is missing or undecodable."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    return image


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="path to an input image")
    parser.add_argument("-o", "--output", default=None,
                        help="output overlay path (default: data/output/density_<name>.jpg)")
    parser.add_argument("--model", default=None,
                        help="checkpoint written by src/train.py; enables count estimation")
    parser.add_argument("--alpha", type=float, default=0.40,
                        help="blend weight of the density overlay")
    args = parser.parse_args(argv)

    image = read_image_bgr(args.image)
    height, width = image.shape[:2]
    output = Path(args.output) if args.output else Path("data/output") / (
        f"density_{Path(args.image).stem}.jpg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.model:
        model, config = load_model(args.model)
        stride = int(config.get("stride", 4))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        density = predict_density_map(model, rgb, stride=stride)
        predicted = float(density.sum())
        display = upsample_density(density, height, width)
        overlay = overlay_density(image, display, alpha=args.alpha)
        cv2.imwrite(str(output), overlay)
        print(f"estimated people in frame: {predicted:.0f}")
        print(
            "single-view visual density estimate from a model trained on "
            "ShanghaiTech; not a people-tracking or safety system"
        )
    else:
        density = edge_density_map(image)
        score = edge_density_score(image)
        overlay = overlay_density(image, density, alpha=args.alpha)
        cv2.imwrite(str(output), overlay)
        print(f"edge-density proxy={score:.4f}")
        print(
            "edge-density proxy is a texture measure, not a crowd count and not "
            "a safety decision; pass --model for an estimated count"
        )

    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

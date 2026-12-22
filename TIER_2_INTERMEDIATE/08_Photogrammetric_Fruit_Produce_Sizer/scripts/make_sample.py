"""Render a synthetic produce photo so the documented command runs as written.

The project ships no photograph, and ``python -m src.cli photo.jpg`` therefore
cannot run on a fresh clone. This script renders a top-down photo of four
fictional produce items on a plain board at a known scale, so the ``--marker
scalar`` path in the README has something to measure. Nothing here is a real
measurement: the sizes are drawn from a fixed table and printed, which lets a
reader check the pipeline's numbers against the truth it was rendered from.

Usage::

    python scripts/make_sample.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PX_PER_MM = 4.0
IMAGE_MM = (200.0, 150.0)
REFERENCE_WIDTH_MM = 50.0

#: (centre mm, diameter mm, colour BGR, name) - fictional produce, fixed for a seed.
#: Items are spaced so that no two touch: touching produce is the hard case the
#: project documents, and the sample should demonstrate the working path.
ITEMS = (
    ((45.0, 40.0), 50.0, (48, 92, 190), "tomato"),
    ((120.0, 40.0), 45.0, (60, 140, 90), "lime"),
    ((45.0, 110.0), 55.0, (70, 150, 210), "orange"),
    ((125.0, 110.0), 52.0, (70, 165, 55), "kiwi"),
)


def render(seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    width = int(IMAGE_MM[0] * PX_PER_MM)
    height = int(IMAGE_MM[1] * PX_PER_MM)
    board = np.full((height, width, 3), 188, dtype=np.uint8)
    texture = rng.normal(0.0, 2.5, (height, width, 1)).repeat(3, axis=2)
    board = np.clip(board.astype(np.float32) + texture, 0, 255).astype(np.uint8)

    # The scalar reference: a 50 mm printed square, so --marker scalar is valid.
    square = int(REFERENCE_WIDTH_MM * PX_PER_MM)
    cv2.rectangle(board, (20, 20), (20 + square, 20 + square), (30, 30, 30), -1)
    cv2.rectangle(board, (20, 20), (20 + square, 20 + square), (240, 240, 240), 2)

    truth = []
    for (cx_mm, cy_mm), diameter_mm, colour, name in ITEMS:
        centre = (int(cx_mm * PX_PER_MM), int(cy_mm * PX_PER_MM))
        radius = int(diameter_mm * PX_PER_MM / 2.0)
        shade = tuple(int(max(0, min(255, c + rng.integers(-12, 13)))) for c in colour)
        cv2.circle(board, centre, radius, shade, -1, cv2.LINE_AA)
        # No outline stroke: a 2 px stroke would inflate the silhouette by 0.5 mm at
        # this scale, and the truth table states the nominal diameter.
        cv2.circle(board, centre, max(2, radius // 6), tuple(int(c * 1.1) for c in shade), -1)
        truth.append({"name": name, "diameter_mm": diameter_mm,
                      "centre_mm": [cx_mm, cy_mm]})

    board = cv2.GaussianBlur(board, (3, 3), 0.6)
    payload = {
        "note": "Synthetic produce, rendered at a known scale; not a real measurement.",
        "px_per_mm": PX_PER_MM,
        "image_mm": list(IMAGE_MM),
        "reference_width_mm": REFERENCE_WIDTH_MM,
        "items": truth,
    }
    return board, payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "input" / "sample.jpg")
    parser.add_argument("--truth", type=Path,
                        default=PROJECT_ROOT / "data" / "input" / "sample_truth.json")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image, payload = render(args.seed)
    if not cv2.imwrite(str(args.out), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise SystemExit(f"could not write {args.out}")
    args.truth.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({image.shape[1]}x{image.shape[0]}) and {args.truth}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

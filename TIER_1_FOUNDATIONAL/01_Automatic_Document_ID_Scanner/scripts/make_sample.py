"""Render a synthetic sample document so the documented command runs as written.

The project ships no photograph: the README asks for the user's own image and the
input folder is empty on purpose, which means ``python src/main.py
data/input/sample.jpg`` fails on a fresh clone. This script renders a fictional
page (no real names, no identity data) on a desk, projects it through a mild
homography, adds a lighting gradient and sensor noise, and writes
``data/input/sample.jpg``. The output is deterministic for a given seed.

Usage::

    python scripts/make_sample.py
    python scripts/make_sample.py --seed 7 --out data/input/sample.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGE_WIDTH = 640
PAGE_HEIGHT = 880


def render_page() -> np.ndarray:
    """A fictional A4-like page: heading, text lines, a table and a stamp box."""
    page = np.full((PAGE_HEIGHT, PAGE_WIDTH, 3), 246, dtype=np.uint8)
    cv2.rectangle(page, (24, 24), (PAGE_WIDTH - 24, PAGE_HEIGHT - 24), (92, 92, 92), 2)
    cv2.putText(page, "SPECIMEN RECORD", (46, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (30, 30, 30), 2)
    cv2.line(page, (46, 104), (PAGE_WIDTH - 46, 104), (120, 120, 120), 1)
    cv2.putText(page, "Synthetic sample - not a real document", (46, 132),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 110, 110), 1)

    rng = np.random.default_rng(0)
    y = 168
    while y < PAGE_HEIGHT - 260:
        x = 46
        while x < PAGE_WIDTH - 60:
            width = int(rng.integers(24, 70))
            if x + width > PAGE_WIDTH - 60:
                break
            cv2.rectangle(page, (x, y), (x + width, y + 8), (62, 62, 62), -1)
            x += width + int(rng.integers(8, 16))
        y += 20

    top = PAGE_HEIGHT - 230
    for row in range(5):
        cv2.line(page, (46, top + row * 34), (PAGE_WIDTH - 46, top + row * 34),
                 (110, 110, 110), 1)
    for column in range(3):
        left = 46 + column * (PAGE_WIDTH - 92) // 3
        cv2.line(page, (left, top), (left, top + 136), (110, 110, 110), 1)
    cv2.rectangle(page, (PAGE_WIDTH - 190, PAGE_HEIGHT - 90),
                  (PAGE_WIDTH - 60, PAGE_HEIGHT - 40), (90, 90, 200), 2)
    return page


def compose(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    background = np.full((1000, 760, 3), 96, dtype=np.uint8)
    gradient = np.linspace(0.86, 1.12, background.shape[1], dtype=np.float32)
    background = np.clip(background.astype(np.float32) * gradient[None, :, None],
                         0, 255).astype(np.uint8)

    page = render_page()
    source = np.float32([[0, 0], [PAGE_WIDTH - 1, 0],
                         [PAGE_WIDTH - 1, PAGE_HEIGHT - 1], [0, PAGE_HEIGHT - 1]])
    target = np.float32([[120, 60], [650, 96], [616, 936], [96, 892]])
    transform = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(page, transform, (760, 1000))
    mask = cv2.warpPerspective(np.full((PAGE_HEIGHT, PAGE_WIDTH), 255, np.uint8),
                               transform, (760, 1000))
    canvas = background.copy()
    canvas[mask > 0] = warped[mask > 0]

    canvas = np.clip(canvas.astype(np.float32)
                     + rng.normal(0.0, 3.0, canvas.shape), 0, 255).astype(np.uint8)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "data" / "input" / "sample.jpg")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image = compose(args.seed)
    if not cv2.imwrite(str(args.out), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise SystemExit(f"could not write {args.out}")
    print(f"wrote {args.out} ({image.shape[1]}x{image.shape[0]}, synthetic)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

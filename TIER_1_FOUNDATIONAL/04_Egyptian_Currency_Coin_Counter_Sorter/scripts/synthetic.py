"""Render synthetic overhead scenes of Egyptian coins with exact ground truth.

The public photos are only labelled with 0.25, 0.50 and 1.00 EGP coins and carry
no scale reference, so they cannot measure absolute value error. This renderer
produces scenes where every coin's diameter, position and denomination are known
exactly, which is what the synthetic benchmark reports on.

Each coin is drawn at 4x resolution and downsampled, so the rendered edge sits on
the intended radius instead of being biased inwards by a drawn outline. The
renderer models metal colour, a lighting gradient, a rim, embossed marks, a wood
grain background, mild blur, sensor noise and vignetting. It is a controlled test
of the geometry, not a model of real coin appearance.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

SUPERSAMPLE = 4

# BGR colours approximating the metals of each denomination.
COIN_STYLES: Dict[str, Dict] = {
    "5piastres": {"ring": (96, 132, 168), "core": None},
    "10piastres": {"ring": (176, 178, 180), "core": None},
    "25piastres": {"ring": (198, 200, 202), "core": None},
    "50piastres": {"ring": (104, 156, 196), "core": None},
    "1pound": {"ring": (188, 190, 192), "core": (104, 156, 196)},
}
FALLBACK_STYLE = {"ring": (150, 150, 150), "core": None}


def _background(size: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    height, width = size
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :] = (58, 84, 120)  # medium brown wood in BGR

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    phase = rng.uniform(0, 2 * math.pi)
    grain = 9.0 * np.sin(xx / 13.0 + phase) + 5.0 * np.sin(xx / 4.7 + 2 * phase)
    plank = 7.0 * np.sin(yy / 70.0 + phase / 2)
    base += (grain + plank)[..., None]
    base += rng.normal(0, 4.0, base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


def _coin_sprite(
    radius: int,
    style: Mapping,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one coin at high resolution and return ``(sprite, alpha, ring_colour)``."""
    scale = SUPERSAMPLE
    diameter = 2 * radius
    big = diameter * scale
    sprite = np.zeros((big, big, 3), dtype=np.float32)
    centre = (big // 2, big // 2)
    outer = radius * scale

    ring = np.array(
        [np.clip(c + rng.normal(0, 5), 0, 255) for c in style["ring"]], dtype=np.float32
    )
    sprite[:, :] = ring
    if style["core"] is not None:
        # The bimetal core is drawn at reduced contrast: a full-strength core edge
        # would be a second complete circle competing with the coin boundary, and
        # the benchmark is meant to measure the boundary.
        core = np.array(
            [np.clip(c + rng.normal(0, 5), 0, 255) for c in style["core"]], dtype=np.float32
        )
        core = 0.55 * core + 0.45 * ring
        cv2.circle(sprite, centre, int(outer * 0.62), tuple(core.tolist()), -1, cv2.LINE_AA)

    # Embossed detail: a few strokes, enough to break up the flat disc.
    for _ in range(5):
        angle = rng.uniform(0, 2 * math.pi)
        distance = rng.uniform(0.2, 0.6) * outer
        px = int(centre[0] + distance * math.cos(angle))
        py = int(centre[1] + distance * math.sin(angle))
        length = int(outer * rng.uniform(0.2, 0.45))
        colour = tuple(float(c * 0.72) for c in ring)
        cv2.line(
            sprite,
            (px - length // 2, py),
            (px + length // 2, py),
            colour,
            max(2, scale * 2),
            cv2.LINE_AA,
        )

    # A faint inner ring only: a strong one would be a second complete circle
    # competing with the coin boundary in the Hough vote. The rim itself is drawn
    # on the canvas after compositing, centred on the true radius.
    cv2.circle(sprite, centre, int(outer * 0.86), tuple(float(c * 0.97) for c in ring), max(1, scale // 2), cv2.LINE_AA)

    # Directional lighting inside the disc.
    yy, xx = np.mgrid[0:big, 0:big].astype(np.float32)
    light_x, light_y = rng.uniform(-0.6, -0.15), rng.uniform(-0.6, -0.15)
    ramp = 1.0 + 0.3 * (
        (xx - centre[0]) / outer * light_x + (yy - centre[1]) / outer * light_y
    )
    sprite = np.clip(sprite * ramp[..., None], 0, 255)

    alpha = np.zeros((big, big), dtype=np.float32)
    cv2.circle(alpha, centre, outer, 1.0, -1, cv2.LINE_AA)

    small = cv2.resize(sprite, (diameter, diameter), interpolation=cv2.INTER_AREA)
    small_alpha = cv2.resize(alpha, (diameter, diameter), interpolation=cv2.INTER_AREA)
    return np.clip(small, 0, 255), np.clip(small_alpha, 0.0, 1.0), ring


def _paste(canvas: np.ndarray, sprite: np.ndarray, alpha: np.ndarray, centre: Tuple[int, int]) -> None:
    x, y = centre
    radius = sprite.shape[0] // 2
    top, left = y - radius, x - radius
    region = canvas[top : top + sprite.shape[0], left : left + sprite.shape[1]]
    blended = region.astype(np.float32) * (1.0 - alpha[..., None]) + sprite * alpha[..., None]
    canvas[top : top + sprite.shape[0], left : left + sprite.shape[1]] = np.clip(blended, 0, 255)


def _place_coins(
    rng: np.random.Generator,
    radii: Sequence[int],
    size: Tuple[int, int],
    margin: int,
    gap: int,
    attempts: int = 600,
) -> List[Tuple[int, int]]:
    height, width = size
    placed: List[Tuple[int, int]] = []
    for index, radius in enumerate(radii):
        for _ in range(attempts):
            x = int(rng.integers(margin + radius, width - margin - radius))
            y = int(rng.integers(margin + radius, height - margin - radius))
            if all(
                math.hypot(x - px, y - py) >= radius + other + gap
                for (px, py), other in zip(placed, radii[:index])
            ):
                placed.append((x, y))
                break
        else:  # pragma: no cover - only reachable on an over-full scene
            raise RuntimeError("could not place all coins in the scene")
    return placed


def render_scene(
    denominations: Mapping[str, object],
    mm_per_px: float,
    rng: np.random.Generator,
    size: Tuple[int, int] = (640, 640),
    coins_per_scene: int = 6,
    diameter_jitter_mm: float = 0.25,
    blur_sigma: float = 1.0,
    noise_sigma: float = 3.0,
) -> Tuple[np.ndarray, List[Dict]]:
    """Render one scene and return ``(image, ground_truth)``.

    ``denominations`` maps a label to an object with ``diameter_mm``; labels must
    appear in ``COIN_STYLES`` for the metal colours to differ.
    """
    if mm_per_px <= 0:
        raise ValueError("mm_per_px must be positive")
    labels = list(denominations)
    if not labels:
        raise ValueError("at least one denomination is required")

    chosen = [labels[int(rng.integers(0, len(labels)))] for _ in range(coins_per_scene)]
    truth: List[Dict] = []
    radii: List[int] = []
    for label in chosen:
        nominal = float(denominations[label].diameter_mm)
        diameter = nominal + float(rng.uniform(-diameter_jitter_mm, diameter_jitter_mm))
        radius = int(round(diameter / (2.0 * mm_per_px)))
        radii.append(radius)
        truth.append(
            {
                "label": label,
                "diameter_mm": round(diameter, 3),
                "radius_px": radius,
            }
        )

    positions = _place_coins(rng, radii, size, margin=10, gap=12)
    canvas = _background(size, rng)
    for (x, y), radius, item in zip(positions, radii, truth):
        sprite, alpha, ring = _coin_sprite(radius, COIN_STYLES.get(item["label"], FALLBACK_STYLE), rng)
        _paste(canvas, sprite, alpha, (x, y))
        # Rim drawn after compositing, centred on the true radius so the rendered
        # edge is not biased inwards.
        cv2.circle(canvas, (x, y), radius, tuple(float(c * 0.55) for c in ring), 1, cv2.LINE_AA)
        item["x"] = x
        item["y"] = y

    shaded = canvas
    if blur_sigma > 0:
        shaded = cv2.GaussianBlur(shaded, (0, 0), blur_sigma)
    if noise_sigma > 0:
        shaded = np.clip(
            shaded.astype(np.float32) + rng.normal(0, noise_sigma, shaded.shape), 0, 255
        ).astype(np.uint8)

    height, width = shaded.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radial = 1.0 - 0.18 * (
        ((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2
    )
    vignetted = np.clip(shaded.astype(np.float32) * radial[..., None], 0, 255).astype(np.uint8)
    return vignetted, truth

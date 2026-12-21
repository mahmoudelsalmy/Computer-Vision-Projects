"""Synthetic test scenes with a known ground-truth colour image.

The pipeline can only be measured if the true colour image is known, so the
scene below is generated procedurally: a hue/saturation patch grid, a set of
one-pixel line pairs and hard diagonal edges that expose demosaic artefacts,
and a smooth illumination gradient.  Values are treated as linear scene
radiance in 0..1.
"""

from __future__ import annotations

import colorsys

import numpy as np


def make_ground_truth(height: int = 240, width: int = 320, seed: int = 7) -> np.ndarray:
    """Build a deterministic linear-light RGB scene as uint8 (H, W, 3)."""
    if height % 2 or width % 2:
        raise ValueError(f"scene size must be even, got {height}x{width}")
    if height < 64 or width < 64:
        raise ValueError(f"scene size must be at least 64x64, got {height}x{width}")

    rng = np.random.default_rng(seed)
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    cols = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Smooth background: a diagonal illumination ramp with a mild colour tilt.
    image = np.empty((height, width, 3), dtype=np.float32)
    image[:, :, 0] = 0.18 + 0.30 * cols
    image[:, :, 1] = 0.20 + 0.26 * rows
    image[:, :, 2] = 0.26 + 0.22 * (1.0 - 0.5 * cols - 0.5 * rows)

    # Patch grid: hue across columns, saturation/value down the rows.
    margin = max(3, width // 40)
    gap = max(2, width // 100)
    patch_columns, patch_rows = 6, 4
    patch_width = (width - 2 * margin - (patch_columns - 1) * gap) // patch_columns
    patch_height = (height // 2 - margin - (patch_rows - 1) * gap) // patch_rows
    for row in range(patch_rows):
        for column in range(patch_columns):
            hue = column / float(patch_columns)
            value = 0.95 - 0.18 * row
            saturation = 0.95 - 0.12 * row
            red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
            top = margin + row * (patch_height + gap)
            left = margin + column * (patch_width + gap)
            image[top : top + patch_height, left : left + patch_width] = (red, green, blue)

    detail_top = height // 2 + margin
    detail_bottom = height - margin

    # One- and two-pixel line pairs: the classic demosaic stress pattern.
    stripe_widths = (1, 2, 3, 4)
    column = margin
    for index, stripe in enumerate(stripe_widths):
        block = stripe * 6
        if column + block >= width - margin:
            break
        region = image[detail_top:detail_bottom, column : column + block]
        pattern = (np.arange(block) // stripe) % 2
        region[:, pattern == 0] = (0.02, 0.02, 0.02)
        region[:, pattern == 1] = (0.98, 0.98, 0.98)
        column += block + gap * 2

    # Hard diagonal edge in saturated colour: chroma bleeding shows up here.
    if column + 40 < width - margin:
        region = image[detail_top:detail_bottom, column : width - margin]
        local_rows = np.arange(region.shape[0])[:, None]
        local_cols = np.arange(region.shape[1])[None, :]
        mask = (local_rows * 1.5 - local_cols) > 0
        region[mask] = (0.85, 0.06, 0.06)
        region[~mask] = (0.05, 0.10, 0.80)

    # A few small circles: rotational detail at several scales.
    radius = max(3, height // 30)
    for index in range(3):
        centre_row = detail_top + radius + index * (radius * 2 + gap)
        centre_col = width - margin - radius * 3 - index * (radius * 2 + gap)
        if centre_row + radius >= detail_bottom or centre_col - radius <= column:
            continue
        rows_grid, cols_grid = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        disc = rows_grid ** 2 + cols_grid ** 2 <= radius ** 2
        patch = np.zeros((2 * radius + 1, 2 * radius + 1, 3), dtype=np.float32)
        patch[:] = (0.10, 0.75, 0.25) if index % 2 == 0 else (0.75, 0.15, 0.65)
        window = image[
            centre_row - radius : centre_row + radius + 1,
            centre_col - radius : centre_col + radius + 1,
        ]
        window[disc] = patch[disc]

    # Gentle sensor-scale dither so flat areas are not perfectly uniform.
    image += rng.normal(0.0, 0.004, size=image.shape).astype(np.float32)
    return (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def apply_illuminant(rgb: np.ndarray, illuminant: tuple[float, float, float]) -> np.ndarray:
    """Multiply a linear image by a known illuminant colour (a colour cast)."""
    factors = np.asarray(illuminant, dtype=np.float32).reshape(1, 1, 3)
    values = np.asarray(rgb, dtype=np.float32)
    return np.clip(values * factors, 0.0, 255.0)


def ground_truth_float(rgb: np.ndarray) -> np.ndarray:
    """Return the scene as float32 in the 0..255 range used by the metrics."""
    return np.asarray(rgb, dtype=np.float32)

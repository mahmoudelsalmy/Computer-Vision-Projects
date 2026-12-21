"""Colour-filter-array geometry for a 2x2 Bayer sensor.

A Bayer sensor measures exactly one colour per photosite.  The layout is fully
described by the top-left 2x2 tile, written row-major with channel letters:

    RGGB        BGGR        GRBG        GBRG
    R G         B G         G R         G B
    G B         G B         B G         B R

All functions in this module use channel order (R, G, B) and channel indices
0, 1, 2.
"""

from __future__ import annotations

import numpy as np

CHANNEL_NAMES = ("R", "G", "B")

PATTERN_TILES = {
    "RGGB": ((0, 1), (1, 2)),
    "BGGR": ((2, 1), (1, 0)),
    "GRBG": ((1, 0), (2, 1)),
    "GBRG": ((1, 2), (0, 1)),
}

PATTERNS = tuple(PATTERN_TILES)


def validate_pattern(pattern: str) -> str:
    """Return the canonical pattern name or raise ValueError."""
    if not isinstance(pattern, str):
        raise ValueError(f"Bayer pattern must be a string, got {type(pattern).__name__}")
    name = pattern.strip().upper()
    if name not in PATTERN_TILES:
        raise ValueError(
            f"unknown Bayer pattern {pattern!r}; expected one of {', '.join(PATTERNS)}"
        )
    return name


def pattern_tile(pattern: str) -> np.ndarray:
    """Return the 2x2 tile of channel indices for a pattern."""
    return np.array(PATTERN_TILES[validate_pattern(pattern)], dtype=np.int8)


def _check_even(shape: tuple[int, int]) -> None:
    height, width = shape[0], shape[1]
    if height % 2 or width % 2:
        raise ValueError(
            "a 2x2 CFA needs an even height and width; "
            f"got {height}x{width} (crop or pad the image first)"
        )


def channel_map(pattern: str, shape: tuple[int, int]) -> np.ndarray:
    """Return an (H, W) map of the channel index measured at every photosite."""
    _check_even(shape)
    tile = pattern_tile(pattern)
    height, width = shape[0], shape[1]
    rows = np.arange(height) % 2
    cols = np.arange(width) % 2
    return tile[np.ix_(rows, cols)]


def channel_masks(pattern: str, shape: tuple[int, int]) -> np.ndarray:
    """Return a (3, H, W) stack of boolean site masks, one per channel."""
    site = channel_map(pattern, shape)
    return np.stack([site == index for index in range(3)])


def mosaic(rgb: np.ndarray, pattern: str) -> np.ndarray:
    """Sample an (H, W, 3) colour image through a Bayer CFA.

    Returns a single-channel array with the same dtype and scale as the input.
    """
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) colour image, got shape {image.shape}")
    site = channel_map(pattern, image.shape[:2])
    rows, cols = np.indices(site.shape)
    return image[rows, cols, site]


def is_single_channel(image: np.ndarray) -> bool:
    """True for a plain mosaic-shaped array."""
    return np.asarray(image).ndim == 2


def to_rgb_stack(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Spread a mosaic into an (H, W, 3) array with zeros where a channel is unmeasured.

    Useful for teaching and for visualising the sampling density of each channel.
    """
    mosaic_values = np.asarray(raw, dtype=np.float64)
    masks = channel_masks(pattern, mosaic_values.shape)
    return np.stack([np.where(masks[index], mosaic_values, 0.0) for index in range(3)], axis=-1)


def sampling_density(pattern: str) -> dict[str, float]:
    """Fraction of photosites that measure each channel."""
    tile = pattern_tile(pattern)
    return {
        CHANNEL_NAMES[index]: float(np.count_nonzero(tile == index)) / 4.0
        for index in range(3)
    }

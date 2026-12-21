"""White balance and local contrast correction for rectified tags.

The estimators here all assume the rectified card is the whole frame, which is
true after ``rectification.warp_to_canonical``. That removes the largest
failure mode of gray-world on a photographed scene, where a coloured
background drags the channel averages away from the card's own cast.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

WB_METHODS = ("none", "gray_world", "white_patch", "shades_of_gray")

SATURATION_LEVEL = 250.0


def _channel_statistics(
    pixels: np.ndarray,
    method: str,
    p: float,
    percentile: float,
) -> np.ndarray:
    """Per-channel colour statistic used to derive the correction gains."""
    if method == "gray_world":
        return pixels.mean(axis=0)
    if method == "white_patch":
        # Saturated specular pixels are the brightest points in the frame and
        # would otherwise set the white point on their own.
        unsaturated = pixels[pixels.max(axis=1) < SATURATION_LEVEL]
        sample = unsaturated if unsaturated.shape[0] > 100 else pixels
        return np.percentile(sample, percentile, axis=0)
    if method == "shades_of_gray":
        return np.power(np.mean(np.power(pixels, p), axis=0), 1.0 / p)
    raise ValueError(f"Unknown white balance method: {method!r}")


def white_balance(
    image: np.ndarray,
    method: str = "shades_of_gray",
    p: float = 6.0,
    percentile: float = 99.0,
    strength: float = 1.0,
) -> np.ndarray:
    """Neutralise a colour cast with a per-channel gain.

    ``gray_world`` normalises the channel means, ``white_patch`` normalises the
    per-channel bright percentile, and ``shades_of_gray`` uses the Minkowski
    p-norm of each channel. ``strength`` blends between the input (0.0) and the
    full correction (1.0).
    """
    if method not in WB_METHODS:
        raise ValueError(f"Unknown white balance method: {method!r}")
    if image is None or image.size == 0:
        raise ValueError("Cannot white balance an empty image.")
    if method == "none":
        return image.copy()

    source = image.astype(np.float32)
    if source.ndim == 2:
        return image.copy()
    pixels = source.reshape(-1, source.shape[2])
    statistics = np.maximum(_channel_statistics(pixels, method, p, percentile), 1e-3)
    target = float(statistics.max() if method == "white_patch" else statistics.mean())
    gains = target / statistics
    gains = np.power(gains, float(strength))
    corrected = source * gains.reshape(1, 1, -1)
    return np.clip(corrected, 0.0, 255.0).astype(np.uint8)


def channel_means(image: np.ndarray) -> Tuple[float, float, float]:
    """Mean of the blue, green and red channels, for diagnostics and tests."""
    if image.ndim == 2:
        mean = float(image.mean())
        return mean, mean, mean
    means = image.reshape(-1, image.shape[2]).astype(np.float64).mean(axis=0)
    return float(means[0]), float(means[1]), float(means[2])


def flatten_illumination(
    image: np.ndarray,
    sigma_ratio: float = 0.25,
    strength: float = 1.0,
) -> np.ndarray:
    """Divide out slow-varying illumination (shadows, vignetting, glare falloff).

    A wide Gaussian over the luminance channel estimates the illumination
    field. Dividing by it and rescaling to the original mean brightness keeps
    the exposure while flattening gradients. The field is achromatic, so the
    same gain is applied to all channels and the colour cast is left to the
    white balance stage.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot flatten an empty image.")
    source = image.astype(np.float32)
    if source.ndim == 2:
        luminance = source
        channels = source[:, :, None]
    else:
        luminance = source.mean(axis=2)
        channels = source

    height, width = luminance.shape
    sigma = max(2.0, float(sigma_ratio) * max(height, width))
    background = cv2.GaussianBlur(
        luminance, (0, 0), sigma, borderType=cv2.BORDER_REFLECT
    )
    background = np.maximum(background, 1.0)
    relative = background / float(background.mean())
    gain = (1.0 - float(strength)) + float(strength) / relative
    corrected = channels * gain[:, :, None]
    corrected = np.clip(corrected, 0.0, 255.0)
    if image.ndim == 2:
        return corrected[:, :, 0].astype(np.uint8)
    return corrected.astype(np.uint8)


def apply_local_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tiles: int = 8,
) -> np.ndarray:
    """CLAHE on the L channel of LAB, leaving hue and saturation untouched."""
    if image is None or image.size == 0:
        raise ValueError("Cannot enhance an empty image.")
    if image.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tiles), int(tiles)))
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tiles), int(tiles)))
    l_channel = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def correct_illumination(
    image: np.ndarray,
    white_balance_method: str = "shades_of_gray",
    white_balance_strength: float = 1.0,
    shades_of_gray_p: float = 6.0,
    white_patch_percentile: float = 99.0,
    flatten: bool = False,
    flatten_strength: float = 1.0,
    flatten_sigma_ratio: float = 0.25,
    clahe: bool = True,
    clahe_clip: float = 2.0,
    clahe_tiles: int = 8,
) -> np.ndarray:
    """Run the enhancement chain: white balance, optional flattening, CLAHE."""
    result = white_balance(
        image,
        method=white_balance_method,
        p=shades_of_gray_p,
        percentile=white_patch_percentile,
        strength=white_balance_strength,
    )
    if flatten:
        result = flatten_illumination(
            result, sigma_ratio=flatten_sigma_ratio, strength=flatten_strength
        )
    if clahe:
        result = apply_local_contrast(result, clip_limit=clahe_clip, tiles=clahe_tiles)
    return result

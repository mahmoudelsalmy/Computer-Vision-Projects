"""Individual stages of a minimal camera image-signal-processing pipeline.

Every stage is a plain function with an explicit input and output so it can be
inspected, plotted and tested on its own.  Images are (H, W, 3) float32 arrays
in the 0..1 range in RGB channel order, except the raw mosaic which is (H, W)
and keeps the sensor scale (0..255 by default).
"""

from __future__ import annotations

import numpy as np
import cv2

from cfa import channel_masks, pattern_tile, validate_pattern

# OpenCV names a Bayer pattern after the components in the second row of its
# 2x2 tile, which is the reverse of the row-major tile name used here.  The
# mapping was checked empirically: demosaicking a known mosaic with each
# constant and comparing the reconstructed values at every photosite against
# the sample that was actually measured leaves exactly one correct code per
# pattern (see tests/test_stages.py::test_opencv_code_mapping).
OPENCV_CODES = {
    "RGGB": cv2.COLOR_BayerBG2BGR,
    "BGGR": cv2.COLOR_BayerRG2BGR,
    "GRBG": cv2.COLOR_BayerGB2BGR,
    "GBRG": cv2.COLOR_BayerGR2BGR,
}


# --------------------------------------------------------------------------- #
# 1. Black level
# --------------------------------------------------------------------------- #
def apply_black_level(
    raw: np.ndarray, black_level: float = 0.0, white_level: float = 255.0
) -> np.ndarray:
    """Subtract the sensor black level and rescale to 0..1.

    Sensors record a non-zero pedestal in the dark.  Left in place it biases
    every later stage, so it is removed first and the result is normalised by
    the usable range ``white_level - black_level``.
    """
    if white_level <= black_level:
        raise ValueError(
            f"white_level ({white_level}) must be greater than black_level ({black_level})"
        )
    values = np.asarray(raw, dtype=np.float32)
    scaled = (values - black_level) / (white_level - black_level)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# 2. Demosaic
# --------------------------------------------------------------------------- #
def _shift_edge(array: np.ndarray, axis: int, step: int) -> np.ndarray:
    """Shift an array by one sample along an axis, replicating the border."""
    if step == 0:
        return array
    pad_width = [(0, 0), (0, 0)]
    if step > 0:
        pad_width[axis] = (step, 0)
    else:
        pad_width[axis] = (0, -step)
    padded = np.pad(array, pad_width, mode="edge")
    length = array.shape[axis]
    window = [slice(None), slice(None)]
    window[axis] = slice(0, length) if step > 0 else slice(-step, length - step)
    return padded[tuple(window)]


def _nearest_fill(values: np.ndarray, mask: np.ndarray, passes: int = 3) -> np.ndarray:
    """Fill unmeasured sites with the value of the closest measured site."""
    filled = np.where(mask, values, 0.0).astype(np.float32)
    known = mask.copy()
    for _ in range(passes):
        for axis in (0, 1):
            for step in (1, -1):
                candidate = _shift_edge(filled, axis, step)
                candidate_known = _shift_edge(known, axis, step)
                take = (~known) & candidate_known
                filled[take] = candidate[take]
                known |= take
    return filled


def demosaic_nearest(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Replicate the nearest measured sample of each channel.

    A deliberately crude baseline: it keeps every measured value exactly and
    shows how much of the reconstruction quality comes from real interpolation.
    """
    values = np.asarray(raw, dtype=np.float32)
    masks = channel_masks(validate_pattern(pattern), values.shape)
    return np.stack([_nearest_fill(values, masks[index]) for index in range(3)], axis=-1)


# Bilinear reconstruction kernels.  Normalised convolution with these kernels
# is ordinary bilinear interpolation for a 2x2 CFA: the centre weight keeps a
# measured sample untouched, the cross weights average the two or four nearest
# samples of the missing channel.
_KERNEL_CORNER = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)
_KERNEL_CROSS = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=np.float32)


def demosaic_bilinear(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Bilinear interpolation of the missing samples (numpy implementation)."""
    values = np.asarray(raw, dtype=np.float32)
    masks = channel_masks(validate_pattern(pattern), values.shape)
    output = np.empty(values.shape + (3,), dtype=np.float32)
    for channel in range(3):
        kernel = _KERNEL_CROSS if channel == 1 else _KERNEL_CORNER
        mask = masks[channel].astype(np.float32)
        numerator = cv2.filter2D(values * mask, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        denominator = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        output[:, :, channel] = numerator / np.maximum(denominator, 1e-8)
    return np.clip(output, 0.0, 1.0)


def demosaic_opencv(raw: np.ndarray, pattern: str) -> np.ndarray:
    """OpenCV's built-in Bayer bilinear demosaic, for cross-checking."""
    name = validate_pattern(pattern)
    scaled = np.clip(np.asarray(raw, dtype=np.float64) * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    bgr = cv2.cvtColor(scaled, OPENCV_CODES[name])
    return np.clip(bgr[:, :, ::-1].astype(np.float32) / 65535.0, 0.0, 1.0)


# Malvar-He-Cutler gradient-corrected linear filters (ICASSP 2004), scaled by 1/8.
_MALVAR_GREEN = np.array(
    [
        [0, 0, -1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1, 2, 4, 2, -1],
        [0, 0, 2, 0, 0],
        [0, 0, -1, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

_MALVAR_HORIZONTAL = np.array(
    [
        [0, 0, 0.5, 0, 0],
        [0, -1, 0, -1, 0],
        [-1, 4, 5, 4, -1],
        [0, -1, 0, -1, 0],
        [0, 0, 0.5, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

_MALVAR_VERTICAL = _MALVAR_HORIZONTAL.T.copy()

_MALVAR_DIAGONAL = np.array(
    [
        [0, 0, -1.5, 0, 0],
        [0, 2, 0, 2, 0],
        [-1.5, 0, 6, 0, -1.5],
        [0, 2, 0, 2, 0],
        [0, 0, -1.5, 0, 0],
    ],
    dtype=np.float32,
) / 8.0


def demosaic_malvar(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Gradient-corrected linear interpolation (Malvar-He-Cutler).

    Interpolated green carries a Laplacian correction from the measured colour
    plane, and interpolated red/blue carry corrections from both green and the
    opposite colour plane, which keeps edges sharper than plain bilinear.
    """
    name = validate_pattern(pattern)
    values = np.asarray(raw, dtype=np.float32)
    masks = channel_masks(name, values.shape)
    height, width = values.shape

    tile = pattern_tile(name)
    east_site = tile[(np.arange(height) % 2)[:, None], ((np.arange(width) + 1) % 2)[None, :]]

    green_estimate = cv2.filter2D(values, -1, _MALVAR_GREEN, borderType=cv2.BORDER_REFLECT_101)
    horizontal = cv2.filter2D(values, -1, _MALVAR_HORIZONTAL, borderType=cv2.BORDER_REFLECT_101)
    vertical = cv2.filter2D(values, -1, _MALVAR_VERTICAL, borderType=cv2.BORDER_REFLECT_101)
    diagonal = cv2.filter2D(values, -1, _MALVAR_DIAGONAL, borderType=cv2.BORDER_REFLECT_101)

    output = np.empty(values.shape + (3,), dtype=np.float32)
    output[:, :, 1] = np.where(masks[1], values, green_estimate)

    green_site = masks[1]
    for channel in (0, 2):
        opposite = 2 if channel == 0 else 0
        own = masks[channel]
        east_neighbour = (~own) & green_site & (east_site == channel)
        north_neighbour = (~own) & green_site & (east_site != channel)
        opposite_site = masks[opposite]

        plane = np.where(own, values, horizontal)
        plane = np.where(east_neighbour, horizontal, plane)
        plane = np.where(north_neighbour, vertical, plane)
        plane = np.where(opposite_site, diagonal, plane)
        output[:, :, channel] = plane

    return np.clip(output, 0.0, 1.0)


DEMOSAIC_METHODS = {
    "nearest": demosaic_nearest,
    "bilinear": demosaic_bilinear,
    "opencv": demosaic_opencv,
    "malvar": demosaic_malvar,
}


def demosaic(raw: np.ndarray, pattern: str, method: str = "malvar") -> np.ndarray:
    """Dispatch to a demosaic implementation by name."""
    try:
        function = DEMOSAIC_METHODS[method]
    except KeyError:
        raise ValueError(
            f"unknown demosaic method {method!r}; expected one of {', '.join(DEMOSAIC_METHODS)}"
        ) from None
    return function(raw, pattern)


# --------------------------------------------------------------------------- #
# 3. White balance
# --------------------------------------------------------------------------- #
WB_METHODS = ("gray_world", "white_patch", "shades_of_gray", "fixed", "none")


def estimate_white_balance(image: np.ndarray, method: str = "gray_world", **kwargs) -> np.ndarray:
    """Estimate per-channel gains that neutralise a colour cast.

    ``gray_world``   the average scene colour is assumed neutral (mean per channel).
    ``white_patch``  the brightest ``percentile`` of each channel is assumed neutral.
    ``shades_of_gray`` generalises both with a Minkowski norm of order ``p``.
    ``fixed``        the caller supplies ``gains``, for example the multipliers the
                     camera recorded for the frame; nothing is estimated.

    The gains are anchored on the green channel, the usual convention: green
    carries most of the luminance signal, so dividing every gain by the green
    gain removes the colour cast without changing the overall exposure.
    """
    pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3)
    if pixels.size == 0:
        raise ValueError("cannot estimate white balance on an empty image")

    if method == "none":
        gains = np.ones(3, dtype=np.float64)
    elif method == "fixed":
        supplied = kwargs.get("gains")
        if supplied is None:
            raise ValueError("white-balance method 'fixed' needs gains=(red, green, blue)")
        gains = np.asarray(supplied, dtype=np.float64).reshape(-1)
        if gains.size != 3:
            raise ValueError(f"gains must have three values, got {gains.size}")
        if not np.all(np.isfinite(gains)) or np.any(gains <= 0.0):
            raise ValueError(f"gains must be positive and finite, got {gains.tolist()}")
    elif method == "gray_world":
        means = pixels.mean(axis=0)
        gains = means.mean() / np.maximum(means, 1e-8)
    elif method == "white_patch":
        percentile = float(kwargs.get("percentile", 99.0))
        reference = np.percentile(pixels, percentile, axis=0)
        gains = reference.max() / np.maximum(reference, 1e-8)
    elif method == "shades_of_gray":
        order = float(kwargs.get("p", 6.0))
        if order <= 0:
            raise ValueError(f"shades-of-gray order p must be positive, got {order}")
        norms = np.mean(pixels ** order, axis=0) ** (1.0 / order)
        gains = norms.mean() / np.maximum(norms, 1e-8)
    else:
        raise ValueError(f"unknown white-balance method {method!r}; expected one of {WB_METHODS}")

    gains = np.clip(gains, 1e-6, 1e6)
    return (gains / gains[1]).astype(np.float32)


def white_balance(image: np.ndarray, method: str = "gray_world", **kwargs) -> np.ndarray:
    """Apply a white-balance estimator and clip the result to 0..1."""
    values = np.asarray(image, dtype=np.float32)
    gains = estimate_white_balance(values, method, **kwargs)
    return np.clip(values * gains, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# 4. Colour correction
# --------------------------------------------------------------------------- #
def apply_color_correction(image: np.ndarray, matrix: np.ndarray | None = None) -> np.ndarray:
    """Apply a 3x3 colour-correction matrix (identity when ``matrix`` is None)."""
    values = np.asarray(image, dtype=np.float32)
    correction = np.eye(3, dtype=np.float32) if matrix is None else np.asarray(matrix, dtype=np.float32)
    if correction.shape != (3, 3):
        raise ValueError(f"colour-correction matrix must be 3x3, got {correction.shape}")
    corrected = values.reshape(-1, 3) @ correction.T
    return np.clip(corrected, 0.0, 1.0).reshape(values.shape)


def fit_color_correction(
    source: np.ndarray, target: np.ndarray, ridge: float = 1e-6
) -> np.ndarray:
    """Least-squares 3x3 matrix mapping ``source`` pixels onto ``target`` pixels.

    A small ridge term keeps the solve stable for nearly monochrome images.
    """
    source_pixels = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    target_pixels = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    if source_pixels.shape != target_pixels.shape:
        raise ValueError(
            f"source and target must have the same shape, got {source_pixels.shape} and {target_pixels.shape}"
        )
    gram = source_pixels.T @ source_pixels
    ridge_scale = ridge * max(np.trace(gram) / 3.0, 1e-9)
    weights = np.linalg.solve(gram + ridge_scale * np.eye(3), source_pixels.T @ target_pixels)
    return weights.T.astype(np.float32)


# --------------------------------------------------------------------------- #
# 5. Gamma
# --------------------------------------------------------------------------- #
def apply_gamma(image: np.ndarray, exponent: float = 1.0 / 2.2) -> np.ndarray:
    """Encode linear light for display with a power law.

    An exponent below 1 brightens mid-tones; it changes encoding, not the
    underlying measurements, so it is applied last and reported as a contrast
    change rather than a quality gain.
    """
    if exponent <= 0:
        raise ValueError(f"gamma exponent must be positive, got {exponent}")
    values = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    return np.power(values, np.float32(exponent), dtype=np.float32)


# --------------------------------------------------------------------------- #
# 6. Sharpening (off by default)
# --------------------------------------------------------------------------- #
def unsharp_mask(image: np.ndarray, sigma: float = 1.0, amount: float = 0.6) -> np.ndarray:
    """Unsharp masking: add a scaled high-pass residual back to the image."""
    if sigma <= 0:
        raise ValueError(f"sharpen sigma must be positive, got {sigma}")
    values = np.asarray(image, dtype=np.float32)
    blurred = cv2.GaussianBlur(
        values, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )
    return np.clip(values + np.float32(amount) * (values - blurred), 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def to_uint8(image: np.ndarray) -> np.ndarray:
    """Quantise a 0..1 float image to 8-bit for saving."""
    return np.clip(np.asarray(image, dtype=np.float64) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def stage_statistics(image: np.ndarray) -> dict[str, object]:
    """Compact per-stage numbers for the step-through output."""
    values = np.asarray(image, dtype=np.float64)
    stats: dict[str, object] = {
        "shape": tuple(values.shape),
        "dtype": str(np.asarray(image).dtype),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }
    if values.ndim == 3:
        stats["channel_means"] = [float(values[:, :, index].mean()) for index in range(values.shape[2])]
    return stats

"""Synthesis of face manipulations used to build the training and test sets.

Three manipulation families are produced:

``swap_alpha``
    Affine-warp a source face onto a target face, match the colour statistics
    of the pasted region to the target in CIELAB space, and composite it with a
    feathered elliptical alpha mask. This is the family the detector is trained
    on.

``swap_seamless``
    The same idea implemented as a different generator: a stronger warp
    followed by Poisson (seamless-clone) blending, with no alpha feathering.
    Held out entirely; used to measure cross-generator transfer.

``recompress``
    No face content is replaced. The face region alone is resampled and
    JPEG-recompressed at a different quality from the rest of the frame,
    producing a double-compression / resampling mismatch. Held out entirely;
    used to measure transfer to a different class of tampering.

Every frame in every family goes through the same finalisation pipeline
(reflect padding, random crop, photometric jitter, a single JPEG round-trip
drawn from one shared quality distribution), so the only systematic difference
between a real and a manipulated sample is the manipulation itself.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

CHIP_SIZE = 200
PAD = 40
FRAME_SIZE = 256

#: Manipulation strengths used for every family. Drawn per sample.
STRENGTHS = (0.35, 0.55, 0.75, 0.95)

FAMILIES = ("swap_alpha", "swap_seamless", "recompress")


def jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    """Encode to JPEG at ``quality`` and decode back to BGR."""
    quality = int(np.clip(quality, 1, 100))
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed")
    return decoded


def _lab_colour_transfer(source: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    """Match per-channel mean and standard deviation of ``source`` to ``target``."""
    src = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    for channel in range(3):
        s = src[..., channel]
        d = dst[..., channel]
        src[..., channel] = (
            (s - s.mean()) / (s.std() + 1e-6) * (d.std() + 1e-6) + d.mean()
        )
    matched = cv2.cvtColor(np.clip(src, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(matched, float(alpha), source, 1.0 - float(alpha), 0.0)


def _similarity_warp(
    source: np.ndarray, shape: Tuple[int, int], rng: np.random.Generator, strength: float
) -> np.ndarray:
    """Warp ``source`` with a small random similarity transform."""
    height, width = shape
    centre = (width / 2.0, height / 2.0)
    angle = float(rng.uniform(-7.0, 7.0) * strength)
    scale = float(1.0 + rng.uniform(-0.12, 0.12) * strength)
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    matrix[0, 2] += float(rng.uniform(-10.0, 10.0) * strength)
    matrix[1, 2] += float(rng.uniform(-10.0, 10.0) * strength)
    return cv2.warpAffine(
        source,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _ellipse_mask(
    shape: Tuple[int, int],
    axes_scale: float,
    feather_sigma: float,
    rng: np.random.Generator,
    jitter: float = 3.0,
) -> np.ndarray:
    """Soft elliptical mask centred on the frame, returned as float32 in [0, 1]."""
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    centre = (
        int(width / 2 + rng.uniform(-jitter, jitter)),
        int(height / 2 + rng.uniform(-jitter, jitter)),
    )
    axes = (
        max(4, int(width / 2 * axes_scale)),
        max(4, int(height / 2 * axes_scale)),
    )
    cv2.ellipse(mask, centre, axes, 0, 0, 360, 255, -1)
    if feather_sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), float(feather_sigma))
    return mask.astype(np.float32) / 255.0


def face_swap_alpha(
    target: np.ndarray, source: np.ndarray, rng: np.random.Generator, strength: float
) -> np.ndarray:
    """Composite a warped source face onto ``target`` with a feathered alpha mask."""
    strength = float(np.clip(strength, 0.0, 1.0))
    warped = _similarity_warp(source, target.shape[:2], rng, strength)
    warped = _lab_colour_transfer(
        warped, target, alpha=0.4 + 0.6 * strength
    )
    blur_sigma = 0.8 * (1.0 - strength)
    if blur_sigma > 0.05:
        warped = cv2.GaussianBlur(warped, (0, 0), blur_sigma)
    mask = _ellipse_mask(
        target.shape[:2],
        axes_scale=0.80 + 0.05 * strength,
        feather_sigma=2.0 + 10.0 * (1.0 - strength),
        rng=rng,
    )
    opacity = 0.55 + 0.45 * strength
    alpha = (mask * opacity)[..., None]
    blended = target.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def face_swap_seamless(
    target: np.ndarray, source: np.ndarray, rng: np.random.Generator, strength: float
) -> np.ndarray:
    """Poisson-blend a warped source face onto ``target`` (a different generator)."""
    strength = float(np.clip(strength, 0.0, 1.0))
    height, width = target.shape[:2]
    warped = _similarity_warp(source, (height, width), rng, 0.6 + 0.4 * strength)
    warped = _lab_colour_transfer(warped, target, alpha=0.25 + 0.35 * strength)
    mask = _ellipse_mask(
        (height, width),
        axes_scale=0.80,
        feather_sigma=0.0,
        rng=rng,
        jitter=1.5,
    )
    binary = (mask > 0.5).astype(np.uint8) * 255
    centre = (width // 2, height // 2)
    try:
        blended = cv2.seamlessClone(warped, target, binary, centre, cv2.NORMAL_CLONE)
    except cv2.error:
        alpha = (mask * (0.6 + 0.4 * strength))[..., None]
        blended = np.clip(
            target.astype(np.float32) * (1 - alpha) + warped.astype(np.float32) * alpha, 0, 255
        ).astype(np.uint8)
    return blended


def region_recompress(
    frame: np.ndarray, rng: np.random.Generator, strength: float
) -> np.ndarray:
    """Resample and recompress the face region only, leaving the rest of the frame intact."""
    strength = float(np.clip(strength, 0.0, 1.0))
    height, width = frame.shape[:2]
    outer_quality = int(rng.integers(88, 98))
    outer = jpeg_roundtrip(frame, outer_quality)

    scale = 1.0 + 0.35 * strength * float(rng.uniform(0.6, 1.0))
    small = cv2.resize(
        outer, None, fx=1.0 / scale, fy=1.0 / scale, interpolation=cv2.INTER_AREA
    )
    restored = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    inner_quality = int(rng.integers(18, 42))
    inner = jpeg_roundtrip(restored, inner_quality)

    mask = _ellipse_mask(
        (height, width),
        axes_scale=0.72 + 0.05 * strength,
        feather_sigma=4.0,
        rng=rng,
    )[..., None]
    blended = outer.astype(np.float32) * (1.0 - mask) + inner.astype(np.float32) * mask
    return np.clip(blended, 0, 255).astype(np.uint8)


def frame_jitter(image: np.ndarray, rng: np.random.Generator, shift: int = 4) -> np.ndarray:
    """Small global photometric and geometric jitter applied to every family."""
    height, width = image.shape[:2]
    dx = int(rng.integers(-shift, shift + 1))
    dy = int(rng.integers(-shift, shift + 1))
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    gain = float(1.0 + rng.uniform(-0.05, 0.05))
    gamma = float(rng.uniform(0.92, 1.08))
    scaled = np.clip(shifted.astype(np.float32) * gain, 0, 255) / 255.0
    scaled = np.clip((scaled ** gamma) * 255.0, 0, 255)
    return scaled.astype(np.uint8)


def extend_border(chip: np.ndarray, pad: int) -> np.ndarray:
    """Extend a face chip into a larger canvas with a soft, out-of-focus surround.

    The chip is mirrored outwards and then heavily blurred, which turns the
    mirrored content into a soft out-of-focus surround instead of the hard
    hall-of-mirrors halo a plain reflect border would leave around every face.
    """
    replicated = cv2.copyMakeBorder(
        chip, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT_101
    )
    sigma = max(8.0, pad / 2.0)
    # A heavy blur is computed on a downscaled copy and upscaled back: the
    # result is visually identical and roughly an order of magnitude cheaper.
    small = cv2.resize(replicated, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma * 0.25)
    blurred = cv2.resize(small, (replicated.shape[1], replicated.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    mask = np.ones(replicated.shape[:2], dtype=np.float32)
    mask[pad:pad + chip.shape[0], pad:pad + chip.shape[1]] = 0.0
    mask = cv2.GaussianBlur(mask, (0, 0), max(3.0, pad / 4.0))[..., None]
    blended = replicated.astype(np.float32) * (1.0 - mask) + blurred.astype(np.float32) * mask
    return np.clip(blended, 0, 255).astype(np.uint8)


def make_frame(
    chip: np.ndarray,
    rng: np.random.Generator,
    frame_size: int = FRAME_SIZE,
    pad: int = PAD,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Pad a face chip, crop a frame out of it and apply jitter plus one JPEG pass.

    Returns the frame and the ``(dx, dy)`` offset of the crop inside the padded
    image, which lets callers map a face box from padded to frame coordinates.
    """
    padded = extend_border(chip, pad)
    max_dx = padded.shape[1] - frame_size
    max_dy = padded.shape[0] - frame_size
    dx = int(rng.integers(0, max_dx + 1)) if max_dx > 0 else 0
    dy = int(rng.integers(0, max_dy + 1)) if max_dy > 0 else 0
    frame = padded[dy:dy + frame_size, dx:dx + frame_size].copy()
    frame = frame_jitter(frame, rng)
    frame = jpeg_roundtrip(frame, int(rng.integers(70, 96)))
    return frame, (dx, dy)


def apply_family(
    target: np.ndarray,
    source: np.ndarray,
    family: str,
    rng: np.random.Generator,
    strength: float,
) -> np.ndarray:
    """Dispatch to the requested manipulation family."""
    if family == "swap_alpha":
        return face_swap_alpha(target, source, rng, strength)
    if family == "swap_seamless":
        return face_swap_seamless(target, source, rng, strength)
    if family == "recompress":
        return region_recompress(target, rng, strength)
    raise ValueError(f"Unknown manipulation family: {family}")

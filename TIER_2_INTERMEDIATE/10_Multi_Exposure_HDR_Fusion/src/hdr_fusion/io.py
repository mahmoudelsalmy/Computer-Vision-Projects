"""Image loading, size validation and the sRGB transfer functions.

Frames are kept as ``uint8`` RGB arrays on the way in and out of the pipeline,
and as ``float32`` linear RGB in between. The transfer functions implement the
sRGB standard (IEC 61966-2-1), which is the curve a JPEG or PNG viewer applies,
so decoding 8-bit files with :func:`srgb_to_linear` recovers values proportional
to scene radiance as far as the file's own encoding allows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

# sRGB encoding constants.
_SRGB_LINEAR_CUT = 0.0031308
_SRGB_ENCODED_CUT = 0.04045
_SRGB_SLOPE = 12.92
_SRGB_ALPHA = 0.055
_SRGB_GAMMA = 2.4

_REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


class ImageLoadError(ValueError):
    """Raised when an input frame cannot be read as an image."""


class ImageSizeMismatchError(ImageLoadError):
    """Raised when the frames of a bracket do not share one image size."""

    def __init__(self, sizes: Sequence[tuple], paths: Sequence[str]) -> None:
        self.sizes = [tuple(int(v) for v in s) for s in sizes]
        self.paths = [str(p) for p in paths]
        detail = "\n".join(
            f"  - {Path(p).name}: {s[1]}x{s[0]} (width x height)"
            for p, s in zip(self.paths, self.sizes)
        )
        super().__init__(
            "All frames of a bracket must have the same pixel size, because the "
            "merge works pixel by pixel and the frames are assumed to be aligned.\n"
            f"{detail}\n"
            "Resize or re-export the bracket so every frame matches, then rerun."
        )


def load_image(path) -> np.ndarray:
    """Load one image as an ``(H, W, 3)`` ``uint8`` RGB array."""
    import cv2

    path = str(path)
    if not Path(path).is_file():
        raise ImageLoadError(f"Input file does not exist: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise ImageLoadError(f"Input file is empty: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageLoadError(
            f"Cannot decode {Path(path).name} as an image. Supported inputs are "
            "8-bit JPEG, PNG and TIFF files."
        )
    return np.ascontiguousarray(image[:, :, ::-1])


def load_images(paths: Sequence[str]) -> list:
    """Load every frame and check that they share one size.

    Raises
    ------
    ImageLoadError
        A path is missing, empty or not a decodable image.
    ImageSizeMismatchError
        The frames differ in size.
    """
    paths = [str(p) for p in paths]
    if not paths:
        raise ImageLoadError("No input images given")
    images = [load_image(p) for p in paths]
    sizes = [image.shape[:2] for image in images]
    if len(set(sizes)) > 1:
        raise ImageSizeMismatchError(sizes, paths)
    return images


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    """Decode sRGB-encoded values in ``[0, 1]`` to linear light."""
    values = np.asarray(values, dtype=np.float32)
    return np.where(
        values <= _SRGB_ENCODED_CUT,
        values / _SRGB_SLOPE,
        np.power((values + _SRGB_ALPHA) / (1.0 + _SRGB_ALPHA), _SRGB_GAMMA),
    ).astype(np.float32)


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    """Encode linear light in ``[0, 1]`` with the sRGB curve."""
    values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    return np.where(
        values <= _SRGB_LINEAR_CUT,
        values * _SRGB_SLOPE,
        1.055 * np.power(values, 1.0 / _SRGB_GAMMA) - _SRGB_ALPHA,
    ).astype(np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 relative luminance of an ``(H, W, 3)`` RGB array."""
    return np.tensordot(np.asarray(rgb, dtype=np.float32), _REC709, axes=([-1], [0])).astype(
        np.float32
    )


def codes_to_linear(codes: np.ndarray) -> np.ndarray:
    """Convert ``uint8`` sRGB codes to linear ``float32`` in ``[0, 1]``."""
    return srgb_to_linear(np.asarray(codes, dtype=np.float32) / 255.0)


def linear_to_codes(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to ``uint8`` sRGB codes."""
    return np.clip(np.rint(linear_to_srgb(linear) * 255.0), 0, 255).astype(np.uint8)


def save_image(path, image_rgb: np.ndarray, quality: int = 95) -> None:
    """Write an ``uint8`` RGB array, or a float radiance map when the name ends in .hdr."""
    import cv2

    path = str(path)
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)

    array = np.asarray(image_rgb)
    if array.dtype == np.uint8:
        bgr = np.ascontiguousarray(array[:, :, ::-1])
        suffix = target.suffix.lower()
        params = []
        if suffix in (".jpg", ".jpeg"):
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        ok, buffer = cv2.imencode(suffix or ".png", bgr, params)
        if not ok:
            raise ImageLoadError(f"Cannot encode output image {path}")
        buffer.tofile(path)
        return

    if target.suffix.lower() == ".hdr":
        bgr = np.ascontiguousarray(np.asarray(array, dtype=np.float32)[:, :, ::-1])
        if not cv2.imwrite(path, bgr):
            raise ImageLoadError(f"Cannot write radiance map {path}")
        return
    raise ImageLoadError(
        f"Cannot write a float array to {path}; use a .hdr name for the radiance map "
        "or a .png/.jpg name for the tone-mapped image"
    )

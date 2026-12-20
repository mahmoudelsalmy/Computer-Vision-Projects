"""End-to-end rectification of one image."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detection import detect_tag_corners
from .errors import DetectionError, InputError
from .geometry import ID_CARD_ASPECT, as_quad, order_quad, orient_landscape
from .illumination import correct_illumination
from .ocr import extract_text, is_available as ocr_is_available
from .rectification import estimate_aspect, validate_quad, warp_to_canonical


@dataclass
class RectifyOptions:
    """Configuration for :func:`rectify`.

    The defaults are the ones measured in ``docs/results/benchmark.md``.
    """

    aspect: float = ID_CARD_ASPECT
    auto_aspect: bool = False
    width: Optional[int] = None
    manual_corners: Optional[np.ndarray] = None
    white_balance: str = "shades_of_gray"
    white_balance_strength: float = 1.0
    shades_of_gray_p: float = 6.0
    white_patch_percentile: float = 99.0
    flatten: bool = True
    flatten_strength: float = 1.0
    flatten_sigma_ratio: float = 0.25
    clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tiles: int = 8
    ocr: bool = False
    ocr_upscale: float = 2.0
    detection_max_dim: int = 1000
    refine_corners: bool = True


@dataclass
class RectifyResult:
    """Rectified and enhanced versions of one input image."""

    rectified: np.ndarray
    enhanced: np.ndarray
    quad: np.ndarray
    method: str
    aspect: float
    size: Tuple[int, int]
    detection: dict = field(default_factory=dict)
    ocr_text: Optional[str] = None

    def as_dict(self) -> dict:
        payload = {
            "method": self.method,
            "aspect": round(float(self.aspect), 4),
            "size": list(self.size),
            "detection": self.detection,
        }
        if self.ocr_text is not None:
            payload["ocr_text"] = self.ocr_text
        return payload


def load_image(path: str | Path) -> np.ndarray:
    """Read an image from disk, raising :class:`InputError` when unusable."""
    candidate = Path(path)
    if not candidate.exists():
        raise InputError(f"Input image does not exist: {candidate}")
    if not candidate.is_file():
        raise InputError(f"Input path is not a file: {candidate}")
    image = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise InputError(
            f"Input file is not a readable image (missing, empty or unsupported): {candidate}"
        )
    return image


def rectify(image: np.ndarray, options: Optional[RectifyOptions] = None) -> RectifyResult:
    """Detect (or accept) the tag corners, warp, and correct illumination."""
    options = options or RectifyOptions()
    if image is None or image.size == 0:
        raise InputError("Input image is empty.")

    detection_info: dict = {}
    if options.manual_corners is not None:
        quad = orient_landscape(validate_quad(as_quad(options.manual_corners)))
        method = "manual"
    else:
        detection = detect_tag_corners(
            image,
            max_dim=options.detection_max_dim,
            refine=options.refine_corners,
        )
        quad = detection.quad
        method = f"detected:{detection.method}"
        detection_info = detection.as_dict()

    if options.auto_aspect:
        aspect = estimate_aspect(quad)
    else:
        aspect = float(options.aspect)

    rectified, size, _ = warp_to_canonical(
        image, quad, aspect=aspect, width=options.width
    )
    enhanced = correct_illumination(
        rectified,
        white_balance_method=options.white_balance,
        white_balance_strength=options.white_balance_strength,
        shades_of_gray_p=options.shades_of_gray_p,
        white_patch_percentile=options.white_patch_percentile,
        flatten=options.flatten,
        flatten_strength=options.flatten_strength,
        flatten_sigma_ratio=options.flatten_sigma_ratio,
        clahe=options.clahe,
        clahe_clip=options.clahe_clip,
        clahe_tiles=options.clahe_tiles,
    )

    ocr_text: Optional[str] = None
    if options.ocr and ocr_is_available():
        ocr_text = extract_text(enhanced, upscale=options.ocr_upscale)

    return RectifyResult(
        rectified=rectified,
        enhanced=enhanced,
        quad=quad,
        method=method,
        aspect=aspect,
        size=size,
        detection=detection_info,
        ocr_text=ocr_text,
    )


def process_file(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    options: Optional[RectifyOptions] = None,
    rectified_path: Optional[str | Path] = None,
) -> RectifyResult:
    """Rectify an image file and write the enhanced result to disk."""
    options = options or RectifyOptions()
    image = load_image(input_path)
    result = rectify(image, options)

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), result.enhanced):
            raise InputError(f"Could not write output image: {destination}")
    if rectified_path is not None:
        destination = Path(rectified_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), result.rectified):
            raise InputError(f"Could not write rectified image: {destination}")
    return result


def parse_corner_string(value: str) -> np.ndarray:
    """Parse ``"x1,y1;x2,y2;x3,y3;x4,y4"`` into a quadrilateral."""
    points = []
    for chunk in value.replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [part for part in chunk.replace(" ", ",").split(",") if part]
        if len(parts) != 2:
            raise ValueError(
                f"Corner {chunk!r} is not in 'x,y' form; expected four 'x,y' pairs "
                "separated by semicolons."
            )
        points.append((float(parts[0]), float(parts[1])))
    if len(points) != 4:
        raise ValueError(f"Expected four corners, received {len(points)}.")
    return order_quad(points)

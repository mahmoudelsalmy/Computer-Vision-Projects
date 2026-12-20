"""Preprocessing: binarisation, connected-component segmentation and crop
normalisation for Arabic character images.

Arabic letters change shape and join inside a word, so a connected component is
usually a letter fragment or a joined group of letters, not a single character.
This module therefore segments *isolated* character images (and any ink blob it
finds); it does not claim to recover characters from cursive words. See the
project README for the scope discussion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import cv2
import numpy as np

INPUT_SIZE = 32
# AHCD glyphs occupy roughly 16 of 32 pixels (median ink bounding box), i.e. half
# the frame. Crops are normalised to the same ink fraction so that the classifier
# sees inputs with the same scale as its training data.
INK_FRACTION = 0.5


@dataclass
class Component:
    """A segmented ink blob with its crop already normalised for the classifier."""

    x: int
    y: int
    w: int
    h: int
    area: int
    crop: np.ndarray  # uint8, INPUT_SIZE x INPUT_SIZE, 255 = ink
    crop_raw: np.ndarray | None = None  # un-normalised mask, used when merging

    def as_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h, "area": self.area}


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single-channel uint8 image."""
    if image is None:
        raise ValueError("image is None")
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image)
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim != 2:
        raise ValueError(f"unsupported image shape {image.shape}")
    return image


def binarize(image: np.ndarray, method: str = "otsu", blur: int = 3) -> np.ndarray:
    """Return a binary image with ink as 255 and background as 0.

    ``method`` is ``"otsu"`` (global, default) or ``"adaptive"`` (local mean,
    useful for uneven illumination in photographs).
    """
    gray = to_gray(image)
    if blur and blur > 0:
        k = blur if blur % 2 == 1 else blur + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    # Decide the polarity from the border, which is background in a character
    # image. If the border is bright the page is light and ink is dark.
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    dark_ink = float(np.median(border)) > 127.0
    flag = cv2.THRESH_BINARY_INV if dark_ink else cv2.THRESH_BINARY

    if method == "otsu":
        _, bw = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    elif method == "adaptive":
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, flag, 25, 10)
    else:
        raise ValueError(f"unknown binarisation method: {method!r}")
    return bw


def normalize_crop(
    crop: np.ndarray,
    size: int = INPUT_SIZE,
    ink_fraction: float = INK_FRACTION,
) -> np.ndarray:
    """Scale and centre a binary ink crop on a black ``size`` x ``size`` canvas.

    The ink bounding box is scaled so its longest side covers
    ``ink_fraction * size`` pixels, matching the AHCD training images. An empty
    crop returns an all-zero canvas instead of raising, so a caller can decide
    whether to drop it.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0.0 < ink_fraction <= 1.0:
        raise ValueError("ink_fraction must be in (0, 1]")

    canvas = np.zeros((size, size), dtype=np.uint8)
    if crop is None or crop.size == 0:
        return canvas

    ink = crop if crop.dtype == np.uint8 else np.clip(crop, 0, 255).astype(np.uint8)
    if ink.ndim == 3:
        ink = to_gray(ink)
    # Locate the glyph with a tolerant threshold, but keep the original grey
    # levels: re-thresholding after resizing removes the anti-aliased edges that
    # the AHCD training images have, which costs several points of accuracy.
    ys, xs = np.nonzero(ink > 8)
    if xs.size == 0:
        return canvas

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    glyph = ink[y0 : y1 + 1, x0 : x1 + 1]
    h, w = glyph.shape

    target = max(1, int(round(ink_fraction * size)))
    scale = target / max(h, w)
    if 0.85 <= scale <= 1.15:
        # Already at the training scale: keep the original pixels untouched.
        resized = glyph
        new_h, new_w = h, w
    else:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(glyph, (new_w, new_h), interpolation=cv2.INTER_AREA)

    left = (size - new_w) // 2
    top = (size - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def connected_components(
    bw: np.ndarray,
    min_area: int = 20,
    max_area_fraction: float = 0.9,
    size: int = INPUT_SIZE,
    ink_fraction: float = INK_FRACTION,
    source: np.ndarray | None = None,
) -> List[Component]:
    """Label 8-connected ink blobs and return their normalised crops.

    Blobs smaller than ``min_area`` pixels (noise) and larger than
    ``max_area_fraction`` of the image (page frame or scan border) are dropped.

    ``source`` is the original greyscale image. When given, the crop keeps the
    grey levels inside the blob instead of the hard binary mask, which preserves
    anti-aliased strokes and matches the training data more closely.
    """
    if bw is None or bw.size == 0:
        return []
    if bw.ndim != 2:
        bw = to_gray(bw)
    binary = (bw > 127).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    limit = max_area_fraction * binary.size
    components: List[Component] = []
    for label in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < min_area or area > limit:
            continue
        region = labels[y : y + h, x : x + w] == label
        if source is not None:
            src = to_gray(source)
            mask = np.where(region, src[y : y + h, x : x + w], 0).astype(np.uint8)
        else:
            mask = np.where(region, 255, 0).astype(np.uint8)
        components.append(
            Component(
                x=x,
                y=y,
                w=w,
                h=h,
                area=area,
                crop=normalize_crop(mask, size=size, ink_fraction=ink_fraction),
                crop_raw=mask,
            )
        )
    return components


def _merge_two(a: Component, b: Component, size: int, ink_fraction: float) -> Component:
    x0 = min(a.x, b.x)
    y0 = min(a.y, b.y)
    x1 = max(a.x + a.w, b.x + b.w)
    y1 = max(a.y + a.h, b.y + b.h)
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for comp in (a, b):
        region = canvas[comp.y - y0 : comp.y - y0 + comp.h, comp.x - x0 : comp.x - x0 + comp.w]
        raw = comp.crop_raw if comp.crop_raw is not None else comp.crop
        np.maximum(region, (raw > 127).astype(np.uint8) * 255, out=region)
    return Component(
        x=x0,
        y=y0,
        w=x1 - x0,
        h=y1 - y0,
        area=int((canvas > 127).sum()),
        crop=normalize_crop(canvas, size=size, ink_fraction=ink_fraction),
        crop_raw=canvas,
    )


def group_components(
    components: Sequence[Component],
    size: int = INPUT_SIZE,
    ink_fraction: float = INK_FRACTION,
    overlap_ratio: float = 0.5,
    vertical_gap_ratio: float = 0.45,
) -> List[Component]:
    """Attach detached parts (dots, hamza, small strokes) to their letter body.

    Arabic letters carry diacritic dots that are separate connected components.
    Two components are merged when their horizontal spans overlap by at least
    ``overlap_ratio`` of the narrower box and the vertical gap between them is at
    most ``vertical_gap_ratio`` times the taller box. This recovers letter-level
    units for isolated characters; it does not undo cursive joining.
    """
    current = list(components)
    changed = True
    while changed:
        changed = False
        merged: List[Component] = []
        used = [False] * len(current)
        for i in range(len(current)):
            if used[i]:
                continue
            base = current[i]
            for j in range(i + 1, len(current)):
                if used[j]:
                    continue
                other = current[j]
                x_overlap = min(base.x + base.w, other.x + other.w) - max(base.x, other.x)
                narrower = max(1, min(base.w, other.w))
                if x_overlap < overlap_ratio * narrower:
                    continue
                if base.y + base.h < other.y:
                    gap = other.y - (base.y + base.h)
                elif other.y + other.h < base.y:
                    gap = base.y - (other.y + other.h)
                else:
                    gap = 0
                taller = max(base.h, other.h)
                if gap > vertical_gap_ratio * taller:
                    continue
                base = _merge_two(base, other, size, ink_fraction)
                used[j] = True
                changed = True
            used[i] = True
            merged.append(base)
        current = merged
    return current


def sort_reading_order(components: Sequence[Component], line_tolerance: float = 0.6) -> List[Component]:
    """Order components the way Arabic is read: top-to-bottom lines, right-to-left.

    Components are grouped into lines by vertical overlap with the running line
    centre. Within a line the rightmost component comes first.
    """
    if not components:
        return []

    remaining = sorted(components, key=lambda c: (c.y + c.h / 2.0))
    lines: List[List[Component]] = []
    for comp in remaining:
        centre = comp.y + comp.h / 2.0
        if lines:
            last = lines[-1]
            line_centre = sum(c.y + c.h / 2.0 for c in last) / len(last)
            line_height = sum(c.h for c in last) / len(last)
            if abs(centre - line_centre) <= line_tolerance * line_height:
                last.append(comp)
                continue
        lines.append([comp])

    ordered: List[Component] = []
    for line in lines:
        ordered.extend(sorted(line, key=lambda c: c.x, reverse=True))
    return ordered

"""Synthetic tag cards with ground truth, for tests and the benchmark.

Rendering a card and photographing it virtually gives exact corner positions,
exact label text and exact text regions, so detection and enhancement can be
measured without using any real identity document. The generator is fully
seeded: the same seed always produces the same cases.

Degradations cover the conditions the project targets: mixed colour casts,
directional shadows, specular highlights, vignetting, defocus, perspective and
sensor noise.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry import ID_CARD_ASPECT, orient_landscape

FIRST_NAMES = (
    "AHMED", "MAHMOUD", "YOUSSEF", "OMAR", "KHALED", "HASSAN", "MOSTAFA",
    "KARIM", "TAREK", "AMR", "SAMIR", "NADER", "RANIA", "SALMA", "NOUR",
)
LAST_NAMES = (
    "HASSAN", "IBRAHIM", "ELSALMY", "FATHY", "MANSOUR", "ABDELAZIZ", "SALEH",
    "RAMADAN", "ZAKI", "SHAABAN", "MOURAD", "TAHA",
)
GROUPS = ("A", "B", "C", "D", "E")
BUSES = ("BUS 07", "BUS 12", "BUS 14", "BUS 21", "BUS 33")
HOTELS = ("MECCA", "MINA", "AZIZIA", "JUMAIZA")

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


@dataclass
class SyntheticCase:
    """One rendered scene with its ground truth."""

    image: np.ndarray
    quad: np.ndarray
    text: str
    lines: List[str]
    text_region: Tuple[int, int, int, int]
    card_size: Tuple[int, int]
    meta: dict = field(default_factory=dict)


def _find_font() -> Optional[str]:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


_FONT_PATH = _find_font()
_FONT_CACHE: dict = {}


def font_path() -> Optional[str]:
    """Path of the TrueType font used for rendering, or ``None`` if none was found."""
    return _FONT_PATH


def _font(size: int):
    if _FONT_PATH is None:
        return None
    if size not in _FONT_CACHE:
        from PIL import ImageFont

        _FONT_CACHE[size] = ImageFont.truetype(_FONT_PATH, size)
    return _FONT_CACHE[size]


def _text_size(text: str, size: int) -> Tuple[int, int]:
    """Return ``(width, height)`` of a text line rendered at ``size`` pixels."""
    font = _font(size)
    if font is not None:
        left, top, right, bottom = font.getbbox(text)
        return int(right - left), int(bottom - top)
    scale = size / 30.0
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    return int(width), int(height)


def _draw_text(
    canvas: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    size: int,
    colour: Tuple[int, int, int],
) -> None:
    """Draw a text line with its top-left corner at ``origin`` (BGR canvas)."""
    x, y = origin
    font = _font(size)
    if font is not None:
        from PIL import Image, ImageDraw

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        left, top, _, _ = font.getbbox(text)
        draw.text((x - left, y - top), text, font=font, fill=tuple(int(c) for c in colour[::-1]))
        canvas[:, :, :] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        return
    scale = size / 30.0
    baseline = y + int(size * 0.8)
    cv2.putText(
        canvas, text, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA
    )


def random_label(rng: np.random.Generator) -> List[str]:
    """A plausible but entirely invented set of label lines."""
    first = FIRST_NAMES[int(rng.integers(len(FIRST_NAMES)))]
    last = LAST_NAMES[int(rng.integers(len(LAST_NAMES)))]
    serial = int(rng.integers(100000, 999999))
    group = GROUPS[int(rng.integers(len(GROUPS)))]
    bus = BUSES[int(rng.integers(len(BUSES)))]
    hotel = HOTELS[int(rng.integers(len(HOTELS)))]
    return [
        f"{first} {last}",
        f"ID {serial}",
        f"GROUP {group}  {bus}",
        f"{hotel} CAMP",
    ]


def render_card(
    rng: np.random.Generator,
    width: int = 640,
    aspect: float = ID_CARD_ASPECT,
    lines: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, List[str], Tuple[int, int, int, int]]:
    """Render a flat, front-facing tag card.

    Returns ``(card, lines, text_region)`` where ``text_region`` is the
    ``(x0, y0, x1, y1)`` bounding box of the label lines in card pixels.
    """
    height = max(64, int(round(width / aspect)))
    lines = list(lines) if lines is not None else random_label(rng)

    paper = np.array([236.0, 233.0, 226.0]) + rng.normal(0.0, 2.0, 3)
    card = np.tile(np.clip(paper, 0, 255), (height, width, 1)).astype(np.float32)
    card = np.clip(card + rng.normal(0.0, 2.2, (height, width, 1)), 0, 255).astype(np.uint8)

    # Header band with the card title.
    header_height = int(round(0.17 * height))
    band_colour = np.clip(np.array([120.0, 70.0, 40.0]) + rng.normal(0.0, 8.0, 3), 0, 255)
    card[:header_height, :, :] = band_colour.astype(np.uint8)
    title_size = max(10, int(round(0.070 * height)))
    title = "PILGRIM ID"
    _, title_height = _text_size(title, title_size)
    _draw_text(
        card,
        title,
        (int(0.05 * width), int((header_height - title_height) / 2)),
        title_size,
        (255, 255, 255),
    )

    # Portrait placeholder.
    x0, x1 = int(0.05 * width), int(0.31 * width)
    y0, y1 = int(0.25 * height), int(0.84 * height)
    card[y0:y1, x0:x1, :] = np.array([148, 146, 143], np.uint8)
    centre = ((x0 + x1) // 2, y0 + int(0.32 * (y1 - y0)))
    cv2.circle(card, centre, int(0.09 * height), (108, 106, 104), -1, cv2.LINE_AA)
    cv2.ellipse(
        card,
        (centre[0], y0 + int(0.85 * (y1 - y0))),
        (int(0.11 * width), int(0.20 * (y1 - y0))),
        0,
        180,
        360,
        (108, 106, 104),
        -1,
        cv2.LINE_AA,
    )
    cv2.rectangle(card, (x0, y0), (x1, y1), (70, 68, 66), max(1, int(0.004 * height)))

    # Label lines.
    text_x = int(0.35 * width)
    line_size = max(9, int(round(0.062 * height)))
    step = int(round(0.135 * height))
    start_y = int(0.30 * height)
    text_colour = (38, 36, 34)
    region = [width, height, 0, 0]
    for index, line in enumerate(lines):
        line_width, line_height = _text_size(line, line_size)
        origin = (text_x, start_y + index * step)
        _draw_text(card, line, origin, line_size, text_colour)
        region[0] = min(region[0], origin[0])
        region[1] = min(region[1], origin[1])
        region[2] = max(region[2], origin[0] + line_width)
        region[3] = max(region[3], origin[1] + line_height)

    # Machine-readable strip along the bottom.
    strip_size = max(7, int(round(0.045 * height)))
    strip = "".join(str(int(digit)) for digit in rng.integers(0, 10, 18))
    _draw_text(card, strip, (int(0.06 * width), int(0.89 * height)), strip_size, (60, 58, 56))

    cv2.rectangle(card, (0, 0), (width - 1, height - 1), (95, 92, 88), max(1, int(0.005 * height)))

    pad = max(2, int(0.008 * width))
    text_region = (
        max(0, region[0] - pad),
        max(0, region[1] - pad),
        min(width, region[2] + pad),
        min(height, region[3] + pad),
    )
    return card, lines, text_region


def _gaussian_blob(
    shape: Tuple[int, int], centre: Tuple[float, float], sigma: float
) -> np.ndarray:
    height, width = shape
    ys = np.arange(height, dtype=np.float32)[:, None]
    xs = np.arange(width, dtype=np.float32)[None, :]
    cx, cy = centre
    return np.exp(-(((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))).astype(np.float32)


def apply_lighting(
    scene: np.ndarray,
    rng: np.random.Generator,
    severity: float = 1.0,
) -> Tuple[np.ndarray, dict]:
    """Apply mixed illumination, vignetting, defocus and sensor noise."""
    height, width = scene.shape[:2]
    work = scene.astype(np.float32)

    exposure = float(rng.uniform(0.62, 1.18))
    cast = rng.uniform(0.72, 1.28, 3).astype(np.float32)
    cast = cast / float(np.cbrt(np.prod(cast)))
    gains = np.clip(exposure * cast, 0.25, 2.4)
    work = work * gains.reshape(1, 1, 3)

    # Directional shadow: a soft linear ramp across the frame.
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    ys = np.arange(height, dtype=np.float32)[:, None] / max(height - 1, 1)
    xs = np.arange(width, dtype=np.float32)[None, :] / max(width - 1, 1)
    projection = math.cos(angle) * xs + math.sin(angle) * ys
    projection = (projection - projection.min()) / max(float(projection.max() - projection.min()), 1e-6)
    shadow_depth = float(rng.uniform(0.18, 0.52))
    ramp = 1.0 - shadow_depth * severity * (1.0 - projection) ** 1.5
    work = work * ramp[:, :, None]

    # A second, blob-shaped shadow (a hand, a bag, a pillar).
    if rng.random() < 0.75:
        blob = _gaussian_blob(
            (height, width),
            (float(rng.uniform(0.0, 1.0)) * width, float(rng.uniform(0.0, 1.0)) * height),
            float(rng.uniform(0.15, 0.45)) * max(height, width),
        )
        work = work * (1.0 - float(rng.uniform(0.15, 0.42)) * severity * blob[:, :, None])

    # Specular highlight.
    specular = 0.0
    if rng.random() < 0.85:
        blob = _gaussian_blob(
            (height, width),
            (float(rng.uniform(0.1, 0.9)) * width, float(rng.uniform(0.1, 0.9)) * height),
            float(rng.uniform(0.06, 0.16)) * max(height, width),
        )
        specular = float(rng.uniform(35.0, 120.0))
        work = work + specular * severity * blob[:, :, None]

    # Vignetting.
    ys_n = (np.arange(height, dtype=np.float32)[:, None] / height) * 2.0 - 1.0
    xs_n = (np.arange(width, dtype=np.float32)[None, :] / width) * 2.0 - 1.0
    radius = np.sqrt(xs_n ** 2 + ys_n ** 2) / math.sqrt(2.0)
    vignette = 1.0 - float(rng.uniform(0.10, 0.42)) * severity * radius ** 2
    work = work * vignette[:, :, None]

    work = np.clip(work, 0.0, 255.0)

    if rng.random() < 0.45:
        work = cv2.GaussianBlur(work, (0, 0), float(rng.uniform(0.4, 0.9)) * severity)

    noise_sigma = float(rng.uniform(1.2, 6.0)) * severity
    if noise_sigma > 0:
        work = work + rng.normal(0.0, noise_sigma, work.shape).astype(np.float32)
    salt_pepper = float(rng.uniform(0.0005, 0.0035)) * severity
    if salt_pepper > 0:
        mask = rng.random((height, width)) < salt_pepper
        work[mask] = rng.choice([0.0, 255.0], size=int(mask.sum()))[:, None]

    work = np.clip(work, 0.0, 255.0).astype(np.uint8)
    meta = {
        "exposure": round(exposure, 3),
        "channel_gain_bgr": [round(float(value), 3) for value in gains],
        "shadow_depth": round(shadow_depth, 3),
        "specular_amplitude": round(specular, 1),
        "noise_sigma": round(noise_sigma, 3),
    }
    return work, meta


def render_scene(
    card: np.ndarray,
    rng: np.random.Generator,
    scene_size: Tuple[int, int] = (760, 1000),
    degrade: bool = True,
    severity: float = 1.0,
    corner_jitter: float = 0.045,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Photograph ``card`` into a scene and return ``(image, quad, meta)``.

    ``quad`` holds the ground-truth corners in top-left, top-right,
    bottom-right, bottom-left order.
    """
    height, width = scene_size
    card_height, card_width = card.shape[:2]

    base_level = float(rng.uniform(48.0, 118.0))
    background = np.full((height, width, 3), base_level, dtype=np.float32)
    coarse = rng.normal(
        0.0, 16.0, (max(2, height // 16), max(2, width // 16), 1)
    ).astype(np.float32)
    texture = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    background += texture.reshape(height, width, 1) * 0.7
    background += rng.normal(0.0, 4.0, (height, width, 1)).astype(np.float32)
    background = np.clip(background, 0.0, 255.0)

    target_width = float(rng.uniform(0.32, 0.60)) * width
    scale = target_width / float(card_width)
    scaled_width = target_width
    scaled_height = card_height * scale

    angle = math.radians(float(rng.uniform(-20.0, 20.0)))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    half_w, half_h = scaled_width / 2.0, scaled_height / 2.0
    base_corners = np.array(
        [[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]],
        dtype=np.float64,
    )
    rotated = np.stack(
        [
            base_corners[:, 0] * cos_a - base_corners[:, 1] * sin_a,
            base_corners[:, 0] * sin_a + base_corners[:, 1] * cos_a,
        ],
        axis=1,
    )
    jitter = rng.normal(0.0, corner_jitter * max(scaled_width, scaled_height), (4, 2))
    jitter = np.clip(jitter, -0.12 * scaled_width, 0.12 * scaled_width)
    corners = rotated + jitter

    min_xy = corners.min(axis=0)
    max_xy = corners.max(axis=0)
    spare = np.array([width - (max_xy[0] - min_xy[0]), height - (max_xy[1] - min_xy[1])])
    margin = 6.0
    offset = np.array(
        [
            margin + rng.uniform(0.0, max(1.0, spare[0] - 2 * margin)),
            margin + rng.uniform(0.0, max(1.0, spare[1] - 2 * margin)),
        ]
    )
    corners = corners - min_xy + offset

    source = np.array(
        [
            [0.0, 0.0],
            [card_width - 1.0, 0.0],
            [card_width - 1.0, card_height - 1.0],
            [0.0, card_height - 1.0],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    warped = cv2.warpPerspective(card, transform, (width, height), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(
        np.full((card_height, card_width), 255, np.uint8),
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
    )
    mask_float = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 0.8)

    shadow = np.roll(
        mask_float, (int(0.02 * height) + 6, int(0.02 * width) + 6), axis=(0, 1)
    )
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(4.0, 0.02 * width))
    background = background * (1.0 - 0.45 * np.clip(shadow, 0.0, 1.0))[:, :, None]

    scene = (
        background * (1.0 - mask_float[:, :, None])
        + warped.astype(np.float32) * mask_float[:, :, None]
    )
    scene = np.clip(scene, 0.0, 255.0).astype(np.uint8)

    meta = {"scale": round(scale, 4), "rotation_deg": round(math.degrees(angle), 2)}
    if degrade:
        scene, lighting_meta = apply_lighting(scene, rng, severity=severity)
        meta.update(lighting_meta)

    quad = orient_landscape(corners.astype(np.float32))
    return scene, quad, meta


def generate_cases(
    count: int = 100,
    seed: int = 20261220,
    scene_size: Tuple[int, int] = (760, 1000),
    card_width: int = 640,
    severity: float = 1.0,
) -> List[SyntheticCase]:
    """Build ``count`` reproducible cases from one seed."""
    rng = np.random.default_rng(seed)
    cases: List[SyntheticCase] = []
    for index in range(count):
        lines = random_label(rng)
        card, lines, region = render_card(rng, width=card_width, lines=lines)
        image, quad, meta = render_scene(card, rng, scene_size=scene_size, severity=severity)
        cases.append(
            SyntheticCase(
                image=image,
                quad=quad,
                text=" ".join(lines),
                lines=lines,
                text_region=region,
                card_size=(card.shape[1], card.shape[0]),
                meta={"index": index, **meta},
            )
        )
    return cases

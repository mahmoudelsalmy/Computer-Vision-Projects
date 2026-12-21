"""Synthetic scene renderer used by the benchmark.

Each scene is a flat plane, seen through a pinhole camera, that holds a printed
ArUco reference marker and one or more produce items of known true size. The
plane is rendered top-down in millimetres, then projected through a homography
that encodes a chosen camera tilt, so the ground truth (item axes in
millimetres) is exact by construction and independent of the projection.

What the renderer varies per case: camera tilt and azimuth, in-plane layout,
item count and size, item colour, illumination gradient and colour cast, sensor
noise, blur, and partial occlusion of one item by a neutral-coloured object.

What it does not model: lens distortion, real fruit shape (items are ellipses),
specular highlights on waxy skin, or a real cloth background. See the benchmark
limitations in the README.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ARUCO_DICTIONARY = "DICT_4X4_50"
MARKER_ID = 0
MARKER_SIDE_MM = 50.0
QUIET_ZONE_MM = 12.0

# Base hue (OpenCV 0-179) for each produce colour name, kept inside the
# segmentation profiles.
BASE_HUES: Dict[str, int] = {
    "yellow": 25,
    "orange": 14,
    "red": 2,
    "green": 52,
    "purple": 140,
}


@dataclass
class ItemGroundTruth:
    centre_mm: Tuple[float, float]
    major_mm: float
    minor_mm: float
    angle_deg: float
    colour: str
    occluded: bool = False


@dataclass
class Scene:
    image: np.ndarray
    items: List[ItemGroundTruth]
    tilt_deg: float
    azimuth_deg: float
    marker_origin_mm: Tuple[float, float]
    marker_side_mm: float
    marker_corners_px: np.ndarray
    homography_world_to_image: np.ndarray
    world_size_mm: Tuple[float, float]
    case_index: int
    seed: int

    def world_to_plane_mm(self, points_mm: np.ndarray) -> np.ndarray:
        """Express world millimetres in the marker's metric frame."""
        return np.asarray(points_mm, dtype=np.float64) - np.array(self.marker_origin_mm)


def _rotation(tilt_deg: float, azimuth_deg: float) -> np.ndarray:
    tilt = math.radians(tilt_deg)
    azimuth = math.radians(azimuth_deg)
    about_z = np.array(
        [
            [math.cos(azimuth), -math.sin(azimuth), 0.0],
            [math.sin(azimuth), math.cos(azimuth), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    about_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(tilt), -math.sin(tilt)],
            [0.0, math.sin(tilt), math.cos(tilt)],
        ]
    )
    return about_z @ about_x


def camera_homography(
    world_size_mm: Tuple[float, float],
    image_size: Tuple[int, int],
    tilt_deg: float,
    azimuth_deg: float,
    fill_fraction: float = 0.78,
    focal_ratio: float = 1.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Homography from plane millimetres to image pixels for a given pose.

    The camera looks at the plane centre, is rolled so that the tilt axis runs
    at ``azimuth_deg``, and sits at the distance that makes the plane fill
    ``fill_fraction`` of the image width.
    """
    width, height = image_size
    focal = focal_ratio * width
    intrinsics = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]]
    )
    rotation = _rotation(tilt_deg, azimuth_deg)
    centre = np.array([world_size_mm[0] / 2.0, world_size_mm[1] / 2.0, 0.0])
    distance = (world_size_mm[0] * focal) / (fill_fraction * width)
    translation = np.array([0.0, 0.0, distance])
    column = translation - rotation @ centre
    homography = intrinsics @ np.column_stack([rotation[:, 0], rotation[:, 1], column])
    return homography / homography[2, 2], intrinsics


def _light_gradient(
    shape: Tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    """Smooth illumination falloff, built on a coarse grid and upsampled."""
    height, width = shape
    angle = rng.uniform(0, 2 * math.pi)
    strength = rng.uniform(0.06, 0.20)
    coarse = 16
    ys, xs = np.mgrid[0:coarse, 0:coarse].astype(np.float32)
    direction = math.cos(angle) * (xs / (coarse - 1)) + math.sin(angle) * (ys / (coarse - 1))
    direction -= direction.mean()
    small = (1.0 + strength * direction).astype(np.float32)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _draw_background(
    size_px: Tuple[int, int], world_ppm: float, rng: np.random.Generator
) -> np.ndarray:
    width, height = size_px
    base = rng.uniform(196, 214)
    canvas = np.full((height, width, 3), base, np.float32)
    canvas[:, :, 0] += rng.uniform(-4, 4)
    canvas[:, :, 2] -= rng.uniform(0, 8)
    weave = 1.2 * np.sin(np.arange(width, dtype=np.float32) / (9.0 * world_ppm))
    canvas += weave[np.newaxis, :, np.newaxis]
    canvas += rng.normal(0.0, 2.5, size=(height, width, 1)).astype(np.float32)
    return canvas


def _draw_marker(
    canvas: np.ndarray,
    origin_mm: Tuple[float, float],
    world_ppm: float,
    rng: np.random.Generator,
) -> None:
    side_px = int(round(MARKER_SIDE_MM * world_ppm))
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICTIONARY))
    marker = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, side_px)
    x0 = int(round(origin_mm[0] * world_ppm))
    y0 = int(round(origin_mm[1] * world_ppm))
    quiet = int(round(QUIET_ZONE_MM * world_ppm))
    patch = np.full(
        (side_px + 2 * quiet, side_px + 2 * quiet, 3), 242.0, np.float32
    )
    patch += rng.normal(0.0, 2.0, size=patch.shape).astype(np.float32)
    patch[quiet:quiet + side_px, quiet:quiet + side_px] = marker[:, :, np.newaxis]
    canvas[
        y0 - quiet:y0 + side_px + quiet, x0 - quiet:x0 + side_px + quiet
    ] = patch


def _draw_item(
    canvas: np.ndarray,
    item: ItemGroundTruth,
    world_ppm: float,
    rng: np.random.Generator,
) -> None:
    height, width = canvas.shape[:2]
    hue = BASE_HUES[item.colour] + rng.integers(-3, 4)
    saturation = rng.uniform(140, 225)
    value = rng.uniform(150, 235)
    hsv = np.uint8([[[int(hue) % 180, int(saturation), int(value)]]])
    base_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(3).astype(np.float32)

    centre = np.array(item.centre_mm) * world_ppm
    semi_major = item.major_mm * 0.5 * world_ppm
    semi_minor = item.minor_mm * 0.5 * world_ppm
    theta = math.radians(item.angle_deg)
    extent_x = math.sqrt(
        (semi_major * math.cos(theta)) ** 2 + (semi_minor * math.sin(theta)) ** 2
    )
    extent_y = math.sqrt(
        (semi_major * math.sin(theta)) ** 2 + (semi_minor * math.cos(theta)) ** 2
    )
    x0 = max(0, int(centre[0] - extent_x) - 3)
    x1 = min(width, int(centre[0] + extent_x) + 4)
    y0 = max(0, int(centre[1] - extent_y) - 3)
    y1 = min(height, int(centre[1] + extent_y) + 4)
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.ellipse(
        mask,
        (int(round(centre[0])) - x0, int(round(centre[1])) - y0),
        (int(round(semi_major)), int(round(semi_minor))),
        item.angle_deg,
        0,
        360,
        255,
        -1,
    )
    if not np.any(mask):
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xs - centre[0]
    dy = ys - centre[1]
    along = dx * math.cos(theta) + dy * math.sin(theta)
    across = -dx * math.sin(theta) + dy * math.cos(theta)
    radius = np.sqrt((along / semi_major) ** 2 + (across / semi_minor) ** 2)
    light_angle = rng.uniform(0, 2 * math.pi)
    light = (
        math.cos(light_angle) * along / semi_major
        + math.sin(light_angle) * across / semi_minor
    )
    shading = 1.0 + 0.22 * light - 0.30 * np.clip(radius, 0, 1.2) ** 2
    shading = np.clip(shading, 0.45, 1.25)
    colour = base_bgr[np.newaxis, np.newaxis, :] * shading[:, :, np.newaxis]
    colour += rng.normal(0.0, 4.0, size=colour.shape).astype(np.float32)
    region = canvas[y0:y1, x0:x1]
    selector = mask > 0
    region[selector] = colour[selector]
    canvas[y0:y1, x0:x1] = region


def _draw_occluder(
    canvas: np.ndarray,
    item: ItemGroundTruth,
    world_ppm: float,
    rng: np.random.Generator,
) -> None:
    """Draw a neutral object over part of an item, hiding 20-40% of it."""
    height, width = canvas.shape[:2]
    centre = np.array(item.centre_mm) * world_ppm
    offset_angle = rng.uniform(0, 2 * math.pi)
    radius = 0.5 * item.major_mm * world_ppm
    centre = centre + radius * np.array(
        [math.cos(offset_angle), math.sin(offset_angle)]
    ) * rng.uniform(0.35, 0.75)
    cover = 0.45 * item.major_mm * world_ppm
    aspect = rng.uniform(1.2, 2.2)
    half_w = int(round(cover))
    half_h = int(round(cover / aspect))
    x0 = max(0, int(centre[0]) - half_w - 2)
    x1 = min(width, int(centre[0]) + half_w + 3)
    y0 = max(0, int(centre[1]) - half_h - 2)
    y1 = min(height, int(centre[1]) + half_h + 3)
    if x1 <= x0 or y1 <= y0:
        return
    tone = rng.uniform(120, 175)
    patch = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    patch[:, :, :] = np.array([tone, tone + rng.uniform(-6, 6), tone - 6], np.float32)
    patch += rng.normal(0.0, 4.0, size=patch.shape).astype(np.float32)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.ellipse(
        mask,
        (int(centre[0]) - x0, int(centre[1]) - y0),
        (half_w, half_h),
        rng.uniform(0, 180),
        0,
        360,
        255,
        -1,
    )
    region = canvas[y0:y1, x0:x1]
    selector = mask > 0
    region[selector] = patch[selector]
    canvas[y0:y1, x0:x1] = region


def _project(points_mm: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(
        np.asarray(points_mm, dtype=np.float64).reshape(-1, 1, 2), homography
    ).reshape(-1, 2)


def _place_marker(
    homography: np.ndarray,
    world_size_mm: Tuple[float, float],
    image_size: Tuple[int, int],
    rng: np.random.Generator,
    margin_px: float = 22.0,
) -> Tuple[float, float]:
    """Choose a marker position whose projection stays inside the frame."""
    world_w, world_h = world_size_mm
    width, height = image_size
    candidates: List[Tuple[float, float]] = []
    for x in np.linspace(20.0, world_w - MARKER_SIDE_MM - 20.0, 6):
        for y in np.linspace(20.0, world_h - MARKER_SIDE_MM - 20.0, 6):
            candidates.append((float(x), float(y)))
    rng.shuffle(candidates)
    candidates.sort(key=lambda position: position[0] + 0.8 * position[1])
    for x, y in candidates:
        corners = np.array(
            [[x, y], [x + MARKER_SIDE_MM, y], [x + MARKER_SIDE_MM, y + MARKER_SIDE_MM],
             [x, y + MARKER_SIDE_MM]]
        )
        projected = _project(corners, homography)
        if (
            projected[:, 0].min() >= margin_px
            and projected[:, 0].max() <= width - margin_px
            and projected[:, 1].min() >= margin_px
            and projected[:, 1].max() <= height - margin_px
        ):
            return x, y
    return 20.0, 20.0


def render_scene(
    case_index: int,
    seed: int,
    tilt_deg: float,
    world_size_mm: Tuple[float, float] = (300.0, 225.0),
    image_size: Tuple[int, int] = (1152, 864),
    world_ppm: float = 6.0,
    n_items: Optional[int] = None,
) -> Scene:
    """Render one synthetic case. Deterministic for a given ``(seed, case_index)``."""
    rng = np.random.default_rng([int(seed), int(case_index)])
    world_w, world_h = world_size_mm
    size_px = (int(round(world_w * world_ppm)), int(round(world_h * world_ppm)))

    azimuth = float(rng.uniform(0, 360))
    homography, _ = camera_homography(world_size_mm, image_size, tilt_deg, azimuth)
    marker_x, marker_y = _place_marker(homography, world_size_mm, image_size, rng)

    canvas = _draw_background(size_px, world_ppm, rng)
    _draw_marker(canvas, (marker_x, marker_y), world_ppm, rng)

    if n_items is None:
        n_items = int(rng.integers(1, 5))
    items: List[ItemGroundTruth] = []
    colours = list(BASE_HUES)
    marker_centre = np.array(
        [marker_x + MARKER_SIDE_MM / 2.0, marker_y + MARKER_SIDE_MM / 2.0]
    )
    image_w, image_h = image_size
    attempts = 0
    while len(items) < n_items and attempts < 500:
        attempts += 1
        major = float(rng.uniform(38.0, 95.0))
        minor = float(major * rng.uniform(0.55, 0.95))
        angle = float(rng.uniform(0, 180))
        cx = float(rng.uniform(0.16 * world_w, 0.84 * world_w))
        cy = float(rng.uniform(0.16 * world_h, 0.84 * world_h))
        centre_px = _project(np.array([[cx, cy]]), homography)[0]
        if not (
            0.13 * image_w < centre_px[0] < 0.87 * image_w
            and 0.13 * image_h < centre_px[1] < 0.87 * image_h
        ):
            continue
        if np.hypot(cx - marker_centre[0], cy - marker_centre[1]) < (
            MARKER_SIDE_MM / 2.0 + major / 2.0 + 18.0
        ):
            continue
        clear = True
        for other in items:
            gap = math.hypot(cx - other.centre_mm[0], cy - other.centre_mm[1])
            if gap < 0.62 * (major + other.major_mm):
                clear = False
                break
        if not clear:
            continue
        items.append(
            ItemGroundTruth(
                centre_mm=(cx, cy),
                major_mm=major,
                minor_mm=minor,
                angle_deg=angle,
                colour=str(rng.choice(colours)),
            )
        )
    if not items:
        items.append(
            ItemGroundTruth(
                centre_mm=(world_w * 0.6, world_h * 0.55),
                major_mm=70.0,
                minor_mm=55.0,
                angle_deg=15.0,
                colour="yellow",
            )
        )

    for item in items:
        _draw_item(canvas, item, world_ppm, rng)

    if rng.random() < 0.45 and items:
        target = items[int(rng.integers(0, len(items)))]
        target.occluded = True
        _draw_occluder(canvas, target, world_ppm, rng)

    canvas *= _light_gradient((size_px[1], size_px[0]), rng)[:, :, np.newaxis]
    gain = rng.uniform(0.90, 1.08)
    canvas *= np.array(
        [gain * rng.uniform(0.96, 1.04), gain, gain * rng.uniform(0.96, 1.04)],
        np.float32,
    )
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=world_ppm * 0.16)

    # The plane canvas is in world pixels, the homography is in millimetres.
    world_px_to_mm = np.diag([1.0 / world_ppm, 1.0 / world_ppm, 1.0])
    image = cv2.warpPerspective(
        canvas, homography @ world_px_to_mm, image_size, flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    blur = rng.uniform(0.6, 1.4)
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=blur)
    image += rng.normal(0.0, rng.uniform(1.5, 4.0), size=image.shape).astype(np.float32)
    image = np.clip(image, 0, 255).astype(np.uint8)

    marker_corners_world = np.array(
        [
            [marker_x, marker_y],
            [marker_x + MARKER_SIDE_MM, marker_y],
            [marker_x + MARKER_SIDE_MM, marker_y + MARKER_SIDE_MM],
            [marker_x, marker_y + MARKER_SIDE_MM],
        ],
        dtype=np.float64,
    )
    projected = _project(marker_corners_world, homography)
    return Scene(
        image=image,
        items=items,
        tilt_deg=float(tilt_deg),
        azimuth_deg=azimuth,
        marker_origin_mm=(float(marker_x), float(marker_y)),
        marker_side_mm=MARKER_SIDE_MM,
        marker_corners_px=projected,
        homography_world_to_image=homography,
        world_size_mm=world_size_mm,
        case_index=int(case_index),
        seed=int(seed),
    )

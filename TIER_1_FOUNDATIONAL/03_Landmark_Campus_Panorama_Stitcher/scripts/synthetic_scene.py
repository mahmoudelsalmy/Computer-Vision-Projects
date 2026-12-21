"""Synthetic scenes with known camera geometry for the stitching benchmark.

Each scene is rendered once as a large image. Views are crops of that scene
taken along a horizontal path, optionally rotated and shifted, so the exact
pixel mapping between every view and the scene is known analytically. That
mapping is the ground truth the benchmark measures against.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class View:
    """One synthetic view and the transform that maps it back into the scene."""

    image: np.ndarray
    to_scene: np.ndarray  # 3x3 homography: view pixel -> scene pixel
    centre: tuple[float, float]
    angle_deg: float


@dataclass
class SceneCase:
    """A rendered scene plus the views taken from it."""

    scene: np.ndarray
    views: list
    overlap: float
    angles_deg: list
    view_size: tuple[int, int]

    @property
    def images(self) -> list:
        return [view.image for view in self.views]


def render_scene(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    """Render a wide, highly textured scene (facades, windows, foliage, labels)."""
    top = rng.uniform(95, 135, 3).astype(np.float32)
    bottom = rng.uniform(150, 195, 3).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    image = top * (1.0 - ramp) + bottom * ramp
    image = np.repeat(image, width, axis=1).astype(np.float32)

    block_count = max(60, int(width * height / 7000))
    for _ in range(block_count):
        x = int(rng.integers(0, max(1, width - 40)))
        y = int(rng.integers(0, max(1, height - 40)))
        block_w = int(rng.integers(24, 150))
        block_h = int(rng.integers(24, 150))
        colour = tuple(float(value) for value in rng.integers(35, 235, 3))
        cv2.rectangle(image, (x, y), (min(width - 1, x + block_w), min(height - 1, y + block_h)), colour, -1)

        step = max(9, min(block_w, block_h) // 4)
        for window_x in range(x + 4, min(width - 1, x + block_w) - 4, step):
            for window_y in range(y + 4, min(height - 1, y + block_h) - 4, step):
                shade = float(rng.integers(5, 90))
                cv2.rectangle(
                    image,
                    (window_x, window_y),
                    (min(width - 1, window_x + step // 2), min(height - 1, window_y + step // 2)),
                    (shade, shade * 0.9, shade * 1.1),
                    -1,
                )

    for _ in range(int(width * height / 12000)):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        radius = int(rng.integers(6, 45))
        colour = tuple(float(value) for value in rng.integers(20, 230, 3))
        cv2.circle(image, centre, radius, colour, -1)

    for _ in range(int(width * height / 20000)):
        start = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        end = (
            start[0] + int(rng.integers(-260, 260)),
            start[1] + int(rng.integers(-260, 260)),
        )
        cv2.line(image, start, end, tuple(float(v) for v in rng.integers(0, 255, 3)), int(rng.integers(1, 4)))

    image = np.clip(image, 0, 255).astype(np.uint8)
    for _ in range(int(width * height / 45000)):
        position = (int(rng.integers(0, max(1, width - 120))), int(rng.integers(30, height)))
        label = "".join(str(int(rng.integers(0, 10))) for _ in range(int(rng.integers(2, 5))))
        cv2.putText(
            image,
            label,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            float(rng.uniform(0.6, 1.4)),
            (245, 245, 245),
            int(rng.integers(1, 3)),
            cv2.LINE_AA,
        )

    noisy = image.astype(np.float32) + rng.normal(0.0, 4.0, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _rotation(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def make_scene_case(
    seed: int,
    view_size: tuple[int, int] = (720, 540),
    n_views: int = 3,
    overlap: float = 0.45,
    max_rotation_deg: float = 4.0,
    vertical_jitter: float = 12.0,
    photometric_jitter: float = 0.03,
    noise_sigma: float = 1.0,
) -> SceneCase:
    """Render a scene and take ``n_views`` overlapping views with known geometry."""
    rng = np.random.default_rng(seed)
    view_w, view_h = view_size
    if not 0.05 < overlap < 0.9:
        raise ValueError("overlap must be between 0.05 and 0.9")
    if n_views < 2:
        raise ValueError("n_views must be at least 2")

    step = view_w * (1.0 - overlap)
    margin = int(np.ceil(np.hypot(view_w, view_h) / 2.0)) + 8
    span = step * (n_views - 1) + view_w
    scene_w = int(np.ceil(span)) + 2 * margin
    scene_h = view_h + 2 * margin + 2 * int(vertical_jitter) + 2
    scene = render_scene(rng, scene_w, scene_h)

    angles = [0.0] + [float(rng.uniform(-max_rotation_deg, max_rotation_deg)) for _ in range(n_views - 1)]
    centre_y = scene_h / 2.0
    centres = [
        (margin + view_w / 2.0 + index * step, centre_y + float(rng.uniform(-vertical_jitter, vertical_jitter)))
        for index in range(n_views)
    ]

    views = []
    for angle, centre in zip(angles, centres):
        rotation = _rotation(angle)
        centre_vector = np.array([[centre[0]], [centre[1]]])
        origin = np.array([[view_w / 2.0], [view_h / 2.0]])
        to_view = np.eye(3)
        to_view[:2, :2] = rotation[:2, :2]
        to_view[:2, 2:3] = origin - rotation[:2, :2] @ centre_vector

        view_image = cv2.warpPerspective(
            scene,
            to_view,
            (view_w, view_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        to_scene = np.eye(3)
        to_scene[:2, :2] = rotation[:2, :2].T
        to_scene[:2, 2:3] = centre_vector - rotation[:2, :2].T @ origin

        gain = 1.0 + float(rng.uniform(-photometric_jitter, photometric_jitter))
        bias = float(rng.uniform(-4.0, 4.0))
        noisy = view_image.astype(np.float32) * gain + bias
        noisy += rng.normal(0.0, noise_sigma, noisy.shape)
        views.append(
            View(
                image=np.clip(noisy, 0, 255).astype(np.uint8),
                to_scene=to_scene,
                centre=(float(centre[0]), float(centre[1])),
                angle_deg=float(angle),
            )
        )

    return SceneCase(
        scene=scene,
        views=views,
        overlap=float(overlap),
        angles_deg=angles,
        view_size=view_size,
    )


def reference_homographies(case: SceneCase) -> list:
    """Ground-truth homographies mapping each view into the first view's frame."""
    view_w, view_h = case.view_size
    first = case.views[0]
    to_view_first = np.eye(3)
    rotation = _rotation(first.angle_deg)
    to_view_first[:2, :2] = rotation[:2, :2]
    to_view_first[:2, 2:3] = (
        np.array([[view_w / 2.0], [view_h / 2.0]]) - rotation[:2, :2] @ np.array([[first.centre[0]], [first.centre[1]]])
    )
    return [to_view_first @ view.to_scene for view in case.views]


def panorama_reference(case: SceneCase, canvas) -> np.ndarray:
    """Render the ground-truth panorama inside a given canvas frame."""
    view_w, view_h = case.view_size
    first = case.views[0]
    offset = np.array([[1.0, 0.0, canvas.offset_x], [0.0, 1.0, canvas.offset_y], [0.0, 0.0, 1.0]])
    # warpPerspective applies the matrix forwards (source -> destination), so the
    # panorama-to-scene mapping has to be inverted before it is used here.
    return cv2.warpPerspective(
        case.scene,
        np.linalg.inv(first.to_scene @ offset),
        (canvas.width, canvas.height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def panorama_coverage(case: SceneCase, canvas) -> np.ndarray:
    """Count how many ground-truth views cover each panorama pixel."""
    offset = np.array([[1.0, 0.0, canvas.offset_x], [0.0, 1.0, canvas.offset_y], [0.0, 0.0, 1.0]])
    coverage = np.zeros((canvas.height, canvas.width), dtype=np.uint16)
    ones = np.ones((case.view_size[1], case.view_size[0]), dtype=np.uint8) * 255
    for homography in reference_homographies(case):
        warped = cv2.warpPerspective(
            ones,
            offset @ homography,
            (canvas.width, canvas.height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        coverage += (warped > 0).astype(np.uint16)
    return coverage

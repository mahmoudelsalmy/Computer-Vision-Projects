"""Deterministic renderer for synthetic scenes with known marker poses.

Everything the benchmark and the tests need to produce a frame whose ground
truth is known exactly lives here: a pinhole camera, a marker card drawn from
the ArUco dictionary, and a routine that projects the card's four corners and
warps the card texture onto that quadrilateral. Because a planar card is an
exact homography under a pinhole projection, the rendered frame is the frame a
real camera would see (up to sampling, blur and noise), while the pose that
produced it is known without measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .calibration import CameraIntrinsics
from .markers import DEFAULT_DICTIONARY_NAME, get_dictionary


@dataclass(frozen=True)
class SyntheticCamera:
    """A pinhole camera with an explicit, known intrinsics matrix."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]

    @classmethod
    def default(cls, width: int = 1280, height: int = 720, focal: float = 900.0) -> "SyntheticCamera":
        """A 1280x720 camera with a 900 px focal length and no distortion.

        A focal length of 900 px over a 1280 px width corresponds to roughly a
        71 degree horizontal field of view, in the range of a phone main camera.
        """
        if width <= 0 or height <= 0 or focal <= 0:
            raise ValueError("width, height and focal must be positive")
        matrix = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return cls(camera_matrix=matrix, dist_coeffs=np.zeros(5), image_size=(int(width), int(height)))

    @property
    def width(self) -> int:
        return int(self.image_size[0])

    @property
    def height(self) -> int:
        return int(self.image_size[1])

    def intrinsics(self) -> CameraIntrinsics:
        """Expose the true camera as a ``CameraIntrinsics`` object."""
        return CameraIntrinsics(
            camera_matrix=self.camera_matrix.copy(),
            dist_coeffs=self.dist_coeffs.copy(),
            image_size=self.image_size,
        )

    def scaled(self, factor: float) -> "SyntheticCamera":
        """The same camera with its intrinsics scaled for supersampling."""
        matrix = self.camera_matrix.copy() * float(factor)
        matrix[2, 2] = 1.0
        return SyntheticCamera(
            camera_matrix=matrix,
            dist_coeffs=self.dist_coeffs.copy(),
            image_size=(int(round(self.width * factor)), int(round(self.height * factor))),
        )


@dataclass(frozen=True)
class MarkerPlacement:
    """A marker's id and its ground-truth pose in camera coordinates."""

    marker_id: int
    rvec: np.ndarray
    tvec: np.ndarray


def rotation_from_euler(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Rotation matrix for yaw about y, pitch about x and roll about z."""
    yaw = np.radians(float(yaw_deg))
    pitch = np.radians(float(pitch_deg))
    roll = np.radians(float(roll_deg))
    rotate_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]]
    )
    rotate_y = np.array(
        [[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]]
    )
    rotate_z = np.array(
        [[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]]
    )
    return rotate_z @ rotate_y @ rotate_x


# A marker whose own +y axis points up in the image and whose +z axis points
# out of the card towards the viewer, seen by a camera that looks down +z with
# y pointing down the image. The rotation is a 180 degree turn about x.
FRONTAL_ROTATION = np.diag([1.0, -1.0, -1.0])


def pose_facing_camera(
    distance_m: float,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    center: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Pose of a marker placed in front of a camera at the origin.

    The camera looks down its positive z axis. With zero yaw, pitch and roll
    the marker faces the camera upright: its own +y axis points up in the
    image and its +z axis points back towards the camera, which is the pose
    OpenCV's ArUco conventions use. ``yaw`` then turns the marker about its
    vertical axis, ``pitch`` tilts it up or down and ``roll`` rotates it
    within its own plane.
    """
    if not np.isfinite(distance_m) or distance_m <= 0.0:
        raise ValueError("distance_m must be positive")
    rotation = FRONTAL_ROTATION @ rotation_from_euler(yaw_deg, pitch_deg, roll_deg)
    rvec = cv2.Rodrigues(rotation)[0]
    tvec = np.array([center[0], center[1], distance_m], dtype=np.float64).reshape(3, 1)
    return rvec, tvec


def project_points(
    points_3d: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
) -> np.ndarray:
    """Project 3D points into the image plane of the given camera."""
    points = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    projected, _ = cv2.projectPoints(
        points,
        np.asarray(rvec, dtype=np.float64).reshape(3, 1),
        np.asarray(tvec, dtype=np.float64).reshape(3, 1),
        np.asarray(camera_matrix, dtype=np.float64),
        np.zeros(5) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).reshape(-1),
    )
    return projected.reshape(-1, 2)


def _card_quad(card_side: float) -> np.ndarray:
    half = card_side / 2.0
    return np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )


def render_marker_card(
    marker_id: int,
    marker_length: float,
    dictionary_name: str = DEFAULT_DICTIONARY_NAME,
    card_margin_ratio: float = 0.25,
    pixels_per_meter: float = 6000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a printed marker on a white card.

    Returns the card texture and the card's four corners in marker
    coordinates. The marker occupies the central ``marker_length`` square and
    the white margin around it is the quiet zone the detector needs.
    """
    if marker_length <= 0.0:
        raise ValueError("marker_length must be positive")
    if card_margin_ratio < 0.0:
        raise ValueError("card_margin_ratio must not be negative")

    dictionary = get_dictionary(dictionary_name)
    if not 0 <= int(marker_id) < dictionary.bytesList.shape[0]:
        raise ValueError(f"marker id {marker_id} is outside dictionary {dictionary_name}")

    card_side = marker_length * (1.0 + 2.0 * card_margin_ratio)
    marker_px = max(6, int(round(marker_length * pixels_per_meter)))
    card_px = int(round(marker_px * (1.0 + 2.0 * card_margin_ratio)))
    marker_image = cv2.aruco.generateImageMarker(dictionary, int(marker_id), marker_px)

    card = np.full((card_px, card_px), 255, dtype=np.uint8)
    offset = (card_px - marker_px) // 2
    card[offset : offset + marker_px, offset : offset + marker_px] = marker_image
    return card, _card_quad(card_side)


def render_checkerboard(
    board_cols: int = 9,
    board_rows: int = 6,
    square_size: float = 0.025,
    square_pixels: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a chessboard texture and its four outer corners in board coords.

    ``board_cols`` and ``board_rows`` are inner-corner counts, so the printed
    board has one more square in each direction.
    """
    squares_x = int(board_cols) + 1
    squares_y = int(board_rows) + 1
    width = squares_x * square_pixels
    height = squares_y * square_pixels
    texture = np.full((height, width), 255, dtype=np.uint8)
    for row in range(squares_y):
        for column in range(squares_x):
            if (row + column) % 2 == 0:
                texture[
                    row * square_pixels : (row + 1) * square_pixels,
                    column * square_pixels : (column + 1) * square_pixels,
                ] = 0

    board_width = squares_x * square_size
    board_height = squares_y * square_size
    quad = np.array(
        [
            [-board_width / 2.0, board_height / 2.0, 0.0],
            [board_width / 2.0, board_height / 2.0, 0.0],
            [board_width / 2.0, -board_height / 2.0, 0.0],
            [-board_width / 2.0, -board_height / 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    return texture, quad


def _fit_texture(texture: np.ndarray, target_width: float, target_height: float) -> np.ndarray:
    """Downsample a texture that would otherwise alias when warped small."""
    height, width = texture.shape[:2]
    factor = max(1.0, width / max(target_width, 1e-6), height / max(target_height, 1e-6))
    if factor <= 1.05:
        return texture
    size = (max(2, int(round(width / factor))), max(2, int(round(height / factor))))
    return cv2.resize(texture, size, interpolation=cv2.INTER_AREA)


def composite_plane(
    canvas: np.ndarray,
    texture: np.ndarray,
    quad_object_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
    target_scale: float = 2.0,
) -> np.ndarray:
    """Warp a planar texture onto its projected quadrilateral, in place.

    Points behind the camera are rejected rather than projected, which would
    produce a mirrored quadrilateral.
    """
    rotation = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))[0]
    camera_points = np.asarray(quad_object_points, dtype=np.float64) @ rotation.T + np.asarray(
        tvec, dtype=np.float64
    ).reshape(3)
    if np.any(camera_points[:, 2] <= 1e-6):
        return canvas

    quad = project_points(quad_object_points, rvec, tvec, camera_matrix, dist_coeffs)
    if not np.all(np.isfinite(quad)):
        return canvas

    height, width = canvas.shape[:2]
    quad_width = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
    quad_height = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    if quad_width < 1.0 or quad_height < 1.0:
        return canvas

    texture = _fit_texture(texture, target_scale * quad_width, target_scale * quad_height)
    tex_height, tex_width = texture.shape[:2]

    x0 = max(0, int(np.floor(quad[:, 0].min())) - 1)
    y0 = max(0, int(np.floor(quad[:, 1].min())) - 1)
    x1 = min(width, int(np.ceil(quad[:, 0].max())) + 2)
    y1 = min(height, int(np.ceil(quad[:, 1].max())) + 2)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return canvas

    source = np.array(
        [[0.0, 0.0], [tex_width - 1.0, 0.0], [tex_width - 1.0, tex_height - 1.0], [0.0, tex_height - 1.0]],
        dtype=np.float32,
    )
    shifted = (quad - np.array([x0, y0], dtype=np.float64)).astype(np.float32)
    transform = cv2.getPerspectiveTransform(source, shifted)
    size = (x1 - x0, y1 - y0)

    warped = cv2.warpPerspective(texture, transform, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(
        np.full((tex_height, tex_width), 255, np.uint8), transform, size, flags=cv2.INTER_LINEAR
    )
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    region = canvas[y0:y1, x0:x1].astype(np.float32)
    if warped.ndim == 2:
        warped = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    blended = region * (1.0 - alpha) + warped.astype(np.float32) * alpha
    canvas[y0:y1, x0:x1] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    return canvas


def default_background(width: int, height: int) -> np.ndarray:
    """A plain wall-like gradient, so the frame is not a flat fill."""
    vertical = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    base = np.array([112.0, 118.0, 126.0], dtype=np.float32) * (1.0 - vertical)[..., None] + np.array(
        [178.0, 182.0, 186.0], dtype=np.float32
    ) * vertical[..., None]
    background = np.repeat(base, width, axis=1)

    # A soft vignette keeps the illumination from being perfectly uniform.
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radius = np.sqrt(
        ((xx - width / 2.0) / max(width, 1)) ** 2 + ((yy - height / 2.0) / max(height, 1)) ** 2
    )
    background *= (1.0 - 0.35 * radius)[..., None]
    return np.clip(background, 0, 255).astype(np.uint8)


def render_scene(
    placements: Sequence[MarkerPlacement],
    camera: SyntheticCamera,
    *,
    marker_length: float = 0.15,
    dictionary_name: str = DEFAULT_DICTIONARY_NAME,
    background: np.ndarray | None = None,
    supersample: int = 2,
    noise_sigma: float = 1.5,
    blur_sigma: float = 0.6,
    seed: int | None = None,
    card_margin_ratio: float = 0.25,
    pixels_per_meter: float = 6000.0,
) -> np.ndarray:
    """Render a frame containing the given markers at their given poses.

    ``supersample`` renders at a higher resolution and averages down, which
    gives the marker edges the anti-aliasing a real sensor produces. ``blur``
    and ``noise`` are applied after the downsampling, in final-image pixels.
    """
    if supersample < 1:
        raise ValueError("supersample must be at least 1")

    work = camera.scaled(supersample)
    if background is None:
        canvas = default_background(work.width, work.height)
    else:
        canvas = background
        if canvas.shape[:2] != (work.height, work.width):
            canvas = cv2.resize(canvas, (work.width, work.height), interpolation=cv2.INTER_LINEAR)

    for placement in sorted(placements, key=lambda item: float(np.asarray(item.tvec).reshape(3)[2]), reverse=True):
        texture, quad = render_marker_card(
            placement.marker_id,
            marker_length,
            dictionary_name,
            card_margin_ratio,
            pixels_per_meter,
        )
        composite_plane(
            canvas,
            texture,
            quad,
            placement.rvec,
            placement.tvec,
            work.camera_matrix,
            work.dist_coeffs,
            target_scale=float(supersample),
        )

    if supersample > 1:
        canvas = cv2.resize(
            canvas, (camera.width, camera.height), interpolation=cv2.INTER_AREA
        )

    if blur_sigma > 0.0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), float(blur_sigma))
    if noise_sigma > 0.0:
        generator = np.random.default_rng(seed)
        noise = generator.normal(0.0, float(noise_sigma), canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return canvas


def render_checkerboard_view(
    camera: SyntheticCamera,
    rvec: np.ndarray,
    tvec: np.ndarray,
    *,
    board_cols: int = 9,
    board_rows: int = 6,
    square_size: float = 0.025,
    background: np.ndarray | None = None,
    supersample: int = 2,
    noise_sigma: float = 1.0,
    blur_sigma: float = 0.4,
    seed: int | None = None,
) -> np.ndarray:
    """Render one calibration view of a chessboard at a known pose."""
    texture, quad = render_checkerboard(board_cols, board_rows, square_size)
    work = camera.scaled(supersample)
    if background is None:
        canvas = default_background(work.width, work.height)
    else:
        canvas = background
        if canvas.shape[:2] != (work.height, work.width):
            canvas = cv2.resize(canvas, (work.width, work.height), interpolation=cv2.INTER_LINEAR)
    composite_plane(
        canvas, texture, quad, rvec, tvec, work.camera_matrix, work.dist_coeffs, target_scale=float(supersample)
    )
    if supersample > 1:
        canvas = cv2.resize(canvas, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0.0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), float(blur_sigma))
    if noise_sigma > 0.0:
        generator = np.random.default_rng(seed)
        noise = generator.normal(0.0, float(noise_sigma), canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return canvas

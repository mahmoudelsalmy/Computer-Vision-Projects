"""Exhibit content projected through a marker pose.

The overlay is drawn by projecting a texture through the estimated pose: the
four corners of a panel defined in marker coordinates are projected into the
image and the panel texture is warped onto that quadrilateral. As a result
the panel translates, rotates and scales with the marker exactly as a
physical card attached to the marker would.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import CameraIntrinsics
from .pose import MarkerPose

PANEL_TEXTURE_SIZE = (560, 392)  # width, height in pixels
PANEL_WIDTH_FACTOR = 2.0  # panel width, as a multiple of the marker side
PANEL_HEIGHT_FACTOR = 1.4  # panel height, as a multiple of the marker side
PANEL_GAP_FACTOR = 0.6  # marker centre to the panel's bottom edge

_FONT = cv2.FONT_HERSHEY_DUPLEX
_INK = (38, 38, 42)
_PAPER = (247, 246, 243)
_RULE = (196, 196, 196)


@dataclass(frozen=True)
class ExhibitContent:
    """Text and accent colour shown for one marker."""

    marker_id: int
    title: str
    body: str
    accent: tuple[int, int, int] = (150, 96, 44)  # BGR

    def __post_init__(self) -> None:
        if not isinstance(self.marker_id, int) or self.marker_id < 0:
            raise ValueError("marker_id must be a non-negative integer")
        if not self.title or not str(self.title).strip():
            raise ValueError("title must be a non-empty string")
        accent = tuple(int(channel) for channel in self.accent)
        if len(accent) != 3 or any(channel < 0 or channel > 255 for channel in accent):
            raise ValueError("accent must be three BGR channel values in 0..255")


DEFAULT_CONTENT: dict[int, ExhibitContent] = {
    0: ExhibitContent(
        marker_id=0,
        title="Main Hall",
        body="The hall was built in 1908 as the reading room of the university library.",
        accent=(150, 96, 44),
    ),
    1: ExhibitContent(
        marker_id=1,
        title="Astrolabe, 14th c.",
        body="Brass astrolabe used for timekeeping and navigation. Lent by the faculty collection.",
        accent=(60, 90, 150),
    ),
    2: ExhibitContent(
        marker_id=2,
        title="Courtyard",
        body="Open to visitors until sunset. The fountain runs from April to October.",
        accent=(70, 130, 80),
    ),
}


def load_content(path: str | Path) -> dict[int, ExhibitContent]:
    """Load a marker-id to content map from a JSON file.

    The file maps marker ids (as strings) to objects with ``title``, ``body``
    and an optional ``accent`` list of three BGR values.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"content file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"content file is not valid JSON: {path} ({error})") from error
    if not isinstance(data, dict):
        raise ValueError("content file must be a JSON object keyed by marker id")

    content: dict[int, ExhibitContent] = {}
    for key, value in data.items():
        try:
            marker_id = int(key)
        except (TypeError, ValueError) as error:
            raise ValueError(f"content key {key!r} is not a marker id") from error
        if not isinstance(value, dict):
            raise ValueError(f"content for marker {marker_id} must be a JSON object")
        if "title" not in value:
            raise ValueError(f"content for marker {marker_id} has no title")
        content[marker_id] = ExhibitContent(
            marker_id=marker_id,
            title=str(value["title"]),
            body=str(value.get("body", "")),
            accent=tuple(value.get("accent", (150, 96, 44))),
        )
    return content


def _text_scale_to_width(text: str, max_width: int, base_scale: float, thickness: int) -> float:
    """Largest font scale at or below ``base_scale`` that fits ``max_width``."""
    scale = float(base_scale)
    while scale > 0.2:
        width = cv2.getTextSize(text, _FONT, scale, thickness)[0][0]
        if width <= max_width:
            break
        scale *= 0.94
    return scale


def _wrap_text(text: str, max_width: int, scale: float, thickness: int) -> list[str]:
    """Greedy word wrap for ``cv2.putText`` at a fixed font scale."""
    if not text:
        return []
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if cv2.getTextSize(candidate, _FONT, scale, thickness)[0][0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def build_panel_texture(
    content: ExhibitContent,
    size: tuple[int, int] = PANEL_TEXTURE_SIZE,
) -> np.ndarray:
    """Render the exhibit panel as a BGR texture.

    The texture is what gets warped onto the projected panel quadrilateral, so
    its aspect ratio must match ``PANEL_WIDTH_FACTOR / PANEL_HEIGHT_FACTOR``.
    """
    width, height = int(size[0]), int(size[1])
    if width < 64 or height < 64:
        raise ValueError("panel texture must be at least 64x64 pixels")

    texture = np.full((height, width, 3), _PAPER, dtype=np.uint8)
    header_height = int(round(height * 0.27))
    padding = int(round(width * 0.06))

    cv2.rectangle(texture, (0, 0), (width - 1, header_height), tuple(content.accent), thickness=-1)
    cv2.rectangle(texture, (0, 0), (width - 1, height - 1), _RULE, thickness=2)

    title_scale = _text_scale_to_width(content.title, width - 2 * padding, 1.15, 2)
    title_size = cv2.getTextSize(content.title, _FONT, title_scale, 2)[0]
    cv2.putText(
        texture,
        content.title,
        (padding, (header_height + title_size[1]) // 2),
        _FONT,
        title_scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    body_scale = 0.74
    line_height = int(round(height * 0.095))
    lines = _wrap_text(content.body, width - 2 * padding, body_scale, 1)
    y = header_height + int(round(height * 0.10)) + line_height
    for line in lines:
        if y > height - padding:
            break
        cv2.putText(texture, line, (padding, y), _FONT, body_scale, _INK, 1, cv2.LINE_AA)
        y += line_height

    return texture


def panel_object_points(
    marker_length: float,
    width_factor: float = PANEL_WIDTH_FACTOR,
    height_factor: float = PANEL_HEIGHT_FACTOR,
    gap_factor: float = PANEL_GAP_FACTOR,
) -> np.ndarray:
    """Panel corners in marker coordinates, ordered top-left, TR, BR, BL.

    The panel lies in the marker plane and sits above the marker, so it shares
    the marker's orientation and distance while being a physical card above it.
    """
    if marker_length <= 0.0:
        raise ValueError("marker_length must be positive")
    half_width = marker_length * width_factor / 2.0
    bottom = marker_length * gap_factor
    top = bottom + marker_length * height_factor
    return np.array(
        [
            [-half_width, top, 0.0],
            [half_width, top, 0.0],
            [half_width, bottom, 0.0],
            [-half_width, bottom, 0.0],
        ],
        dtype=np.float64,
    )


def project_panel(
    pose: MarkerPose,
    intrinsics: CameraIntrinsics,
    marker_length: float,
    min_side_px: float = 6.0,
) -> np.ndarray | None:
    """Project the panel quad into the image, or ``None`` if it is unusable.

    Returns a ``(4, 2)`` array ordered to match ``panel_object_points``. The
    quad is rejected when any corner falls behind the camera or when the
    projected panel is too small to be legible, which happens when a marker is
    detected at a long distance.
    """
    points = panel_object_points(marker_length)
    rotation = pose.rotation_matrix
    translation = pose.translation
    camera_points = points @ rotation.T + translation
    if np.any(camera_points[:, 2] <= 1e-6):
        return None

    quad = intrinsics.project(points, pose.rvec, pose.tvec)
    if not np.all(np.isfinite(quad)):
        return None

    top = np.linalg.norm(quad[1] - quad[0])
    side = np.linalg.norm(quad[3] - quad[0])
    if min(top, side) < min_side_px:
        return None
    return quad


def _warp_quad(
    image: np.ndarray,
    texture: np.ndarray,
    quad: np.ndarray,
    target_scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Warp ``texture`` onto ``quad`` and return the ROI and its alpha mask."""
    height, width = image.shape[:2]
    tex_h, tex_w = texture.shape[:2]

    quad_width = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
    quad_height = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    if quad_width < 1.0 or quad_height < 1.0:
        return np.zeros((0, 0, 3), np.uint8), np.zeros((0, 0), np.float32), 0, 0

    # Downsample the texture when it would otherwise alias badly, and keep it
    # at roughly twice the target size so that linear interpolation has room.
    factor = max(1.0, max(tex_w / (target_scale * quad_width), tex_h / (target_scale * quad_height)))
    if factor > 1.05:
        texture = cv2.resize(
            texture,
            (max(2, int(round(tex_w / factor))), max(2, int(round(tex_h / factor)))),
            interpolation=cv2.INTER_AREA,
        )
        tex_h, tex_w = texture.shape[:2]

    x0 = max(0, int(np.floor(quad[:, 0].min())) - 1)
    y0 = max(0, int(np.floor(quad[:, 1].min())) - 1)
    x1 = min(width, int(np.ceil(quad[:, 0].max())) + 2)
    y1 = min(height, int(np.ceil(quad[:, 1].max())) + 2)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((0, 0, 3), np.uint8), np.zeros((0, 0), np.float32), 0, 0

    source = np.array(
        [[0.0, 0.0], [tex_w - 1.0, 0.0], [tex_w - 1.0, tex_h - 1.0], [0.0, tex_h - 1.0]],
        dtype=np.float64,
    )
    shifted = quad.astype(np.float64) - np.array([x0, y0], dtype=np.float64)
    transform = cv2.getPerspectiveTransform(source.astype(np.float32), shifted.astype(np.float32))
    size = (x1 - x0, y1 - y0)
    warped = cv2.warpPerspective(
        texture, transform, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    mask = cv2.warpPerspective(
        np.full((tex_h, tex_w), 255, np.uint8),
        transform,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, mask.astype(np.float32) / 255.0, x0, y0


def composite_texture(image: np.ndarray, texture: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Alpha-composite ``texture`` onto the quadrilateral ``quad`` in place."""
    warped, mask, x0, y0 = _warp_quad(image, texture, quad)
    if warped.size == 0:
        return image
    height, width = warped.shape[:2]
    region = image[y0 : y0 + height, x0 : x0 + width].astype(np.float32)
    alpha = mask[..., None]
    blended = region * (1.0 - alpha) + warped.astype(np.float32) * alpha
    image[y0 : y0 + height, x0 : x0 + width] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    return image


def draw_pose_axes(
    image: np.ndarray, pose: MarkerPose, intrinsics: CameraIntrinsics, marker_length: float
) -> np.ndarray:
    """Draw the marker's x (red), y (green) and z (blue) axes."""
    cv2.drawFrameAxes(
        image,
        np.asarray(intrinsics.camera_matrix, dtype=np.float64),
        np.asarray(intrinsics.dist_coeffs, dtype=np.float64).reshape(-1),
        np.asarray(pose.rvec, dtype=np.float64).reshape(3, 1),
        np.asarray(pose.tvec, dtype=np.float64).reshape(3, 1),
        float(marker_length) * 0.5,
        2,
    )
    return image


def render_overlay(
    frame: np.ndarray,
    poses: list[MarkerPose],
    content: dict[int, ExhibitContent],
    intrinsics: CameraIntrinsics,
    marker_length: float,
    *,
    draw_axes: bool = True,
    draw_marker_outline: bool = True,
    min_panel_side_px: float = 6.0,
) -> np.ndarray:
    """Draw the anchored exhibit panels for every pose with known content.

    Panels are drawn far-to-near so that a nearer marker's panel is not
    covered by a farther one, which keeps overlapping exhibits readable.
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame must be a non-empty numpy array")
    output = frame.copy()
    for pose in sorted(poses, key=lambda item: item.distance_m, reverse=True):
        panel = content.get(pose.marker_id)
        if panel is None:
            continue
        quad = project_panel(pose, intrinsics, marker_length, min_side_px=min_panel_side_px)
        if quad is None:
            continue
        texture = build_panel_texture(panel)
        composite_texture(output, texture, quad)
        if draw_axes:
            draw_pose_axes(output, pose, intrinsics, marker_length)
        if draw_marker_outline:
            corners = np.array(
                [[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.5, 0.0]],
                dtype=np.float64,
            ) * marker_length
            outline = intrinsics.project(corners, pose.rvec, pose.tvec).astype(np.int32)
            cv2.polylines(output, [outline.reshape(-1, 1, 2)], True, tuple(panel.accent), 2, cv2.LINE_AA)
    return output

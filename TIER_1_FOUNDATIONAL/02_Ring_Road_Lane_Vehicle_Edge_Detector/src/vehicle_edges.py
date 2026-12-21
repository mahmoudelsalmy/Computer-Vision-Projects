"""Vehicle-edge detection on top of oriented Sobel edges.

The lane half of this project fits straight lane boundaries. This module adds
the second half named in the project title: it finds vehicle candidates ahead of
the camera from their edges, without any learned model.

Pipeline:

1. Sobel gradients are split by orientation into a vertical-edge map (the sides
   of a vehicle) and a horizontal-edge map (its roof line and bumper).
2. The vertical map is thresholded and closed along its own direction, then
   reduced to connected components. A component that is tall and narrow is a
   candidate vehicle side.
3. Two side edges form a candidate box when they are a plausible distance
   apart, stand on the same ground row, overlap vertically, and each is about as
   long as a box of that apparent width should be tall. A vehicle is a box of
   known physical width and height, so its apparent height follows its apparent
   width: ``height = width * VEHICLE_HEIGHT_M / VEHICLE_WIDTH_M``.
4. Each candidate is scored on how well both sides are supported by vertical
   edges, how well its top and bottom are supported by horizontal edges, and how
   much its interior differs from the road around it.
5. Candidates below the score threshold are dropped and the rest are thinned by
   non-maximum suppression.

Nothing here classifies a vehicle, tracks it over time or estimates its range;
it reports image-space boxes and their scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Sobel edge maps. The gradient of a vertical edge points horizontally, so an
# edge counts as vertical when its gradient stays within this many degrees of
# the horizontal axis. The magnitude is clipped at 255, which a 3x3 Sobel
# reaches at a grey-level step of about 64.
SOBEL_KSIZE = 3
VERTICAL_ANGLE_TOLERANCE_DEG = 25.0
SOBEL_SCALE = 1.0

# Vehicle geometry. The box height follows the apparent width, so these values
# only fix the aspect ratio, not the range of the vehicle.
VEHICLE_WIDTH_M = 1.8
VEHICLE_HEIGHT_M = 1.5
HEIGHT_WIDTH_RATIO = VEHICLE_HEIGHT_M / VEHICLE_WIDTH_M
# Height of the camera above the road plane. With a pinhole camera the ground
# contact row of a box of apparent width ``w`` sits ``(camera_height / width) * w``
# rows below the horizon, whatever the focal length or the range: the two terms
# cancel. That relation is the road-plane check on a candidate box.
CAMERA_HEIGHT_M = 1.4
BOTTOM_ROW_TOLERANCE_FRAC = 0.25

# The road ROI for vehicles starts just above the horizon row. A car is taller
# than the 1.4 m camera, so its roof always projects a little above the horizon
# (about 4 px at 8 m, 1 px at 30 m); a mask that began at the horizon row would
# cut the top off every vehicle it is looking for.
VEHICLE_ROI_TOP_Y = 0.42

# Side edges.
EDGE_THRESHOLD = 80
VERTICAL_CLOSE_KERNEL = (7, 1)
MIN_SIDE_RUN_PX = 12
# A side edge that runs into the bottom of the frame belongs to a surface that
# starts at the camera, such as a tar seam or a lane edge, not to a vehicle whose
# contact row is visible. It also marks the near range limit of the detector.
FRAME_BOTTOM_MARGIN_PX = 8

# Candidate geometry, in pixels of the 640x360 frames the project documents.
# Frames of another size are handled by scaling every pixel parameter with the
# frame width, because the geometry of a vehicle depends on the focal length and
# not on the sensor resolution: doubling the width doubles every apparent size.
REFERENCE_WIDTH_PX = 640
MIN_BOX_WIDTH_PX = 16
MAX_BOX_WIDTH_PX = 220
MIN_VERTICAL_OVERLAP = 0.55
MAX_BOTTOM_OFFSET_FRAC = 0.25
SIDE_LENGTH_TOLERANCE = (0.5, 1.6)

# Scoring.
SIDE_BAND_PX = 2
HORIZONTAL_BAND_PX = 2
CONTRAST_MARGIN_PX = 6
SIDE_WEIGHT = 0.50
HORIZONTAL_WEIGHT = 0.30
CONTRAST_WEIGHT = 0.20
SCORE_THRESHOLD = 0.45
NMS_IOU_THRESHOLD = 0.40
# A box that sits almost entirely inside a stronger one is the same vehicle seen
# through a smaller pair of edges (a window inside a body, say), not a second
# vehicle. Suppress it on containment as well as on overlap.
NMS_CONTAINMENT_THRESHOLD = 0.70

BOX_COLOR = (0, 0, 255)
BOX_THICKNESS = 2

Box = tuple[int, int, int, int]


def vehicle_roi_mask(shape: tuple[int, int], top_y_ratio: float = VEHICLE_ROI_TOP_Y) -> np.ndarray:
    """Binary mask (uint8, 0/255) of the road region below the horizon row."""
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[int(top_y_ratio * height) :, :] = 255
    return mask


def _to_uint8(magnitude: np.ndarray) -> np.ndarray:
    """Scale a Sobel magnitude map into uint8."""
    return np.clip(magnitude * SOBEL_SCALE, 0, 255).astype(np.uint8)


def oriented_edge_maps(
    gray: np.ndarray, angle_tolerance_deg: float = VERTICAL_ANGLE_TOLERANCE_DEG
) -> tuple[np.ndarray, np.ndarray]:
    """Split Sobel edges into ``(vertical_edges, horizontal_edges)``.

    Both maps are uint8 images of the same shape as ``gray``. The vertical map
    keeps the magnitude of edges whose gradient is within
    ``angle_tolerance_deg`` of horizontal (the sides of a vehicle); the
    horizontal map keeps the complementary edges (roof line, bumper).
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=SOBEL_KSIZE)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=SOBEL_KSIZE)
    magnitude = cv2.magnitude(gx, gy)
    # 0 degrees means a purely horizontal gradient, i.e. a vertical edge.
    angle = np.degrees(np.arctan2(np.abs(gy), np.abs(gx)))
    vertical = np.where(angle <= angle_tolerance_deg, magnitude, 0.0)
    horizontal = np.where(angle >= 90.0 - angle_tolerance_deg, magnitude, 0.0)
    return _to_uint8(vertical), _to_uint8(horizontal)


def vertical_edge_mask(
    vertical_edges: np.ndarray,
    threshold: int = EDGE_THRESHOLD,
    close_kernel: tuple[int, int] | None = VERTICAL_CLOSE_KERNEL,
) -> np.ndarray:
    """Binary (0/255) mask of the strong vertical edges, closed along the edge.

    Closing with a tall narrow kernel joins the gaps that a single edge picks up
    from sensor noise, without bridging two edges that are side by side.
    """
    binary = np.where(vertical_edges >= threshold, 255, 0).astype(np.uint8)
    if close_kernel is not None:
        kernel = np.ones(close_kernel, dtype=np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


@dataclass
class SideEdge:
    """One tall, narrow vertical edge: a candidate side of a vehicle."""

    column: int
    top: int
    bottom: int
    strength: float

    @property
    def height(self) -> int:
        """Number of rows the edge spans, inclusive."""
        return self.bottom - self.top + 1


def longest_vertical_run(component: np.ndarray) -> tuple[int, int, int] | None:
    """Longest column of set pixels in a binary component.

    Returns ``(column, top_row, bottom_row)`` relative to the component, or
    ``None`` when it has no set pixel. Taking the longest run per component
    keeps a vehicle side usable when the component also swallowed a lane marking
    or a shadow edge that crosses it.
    """
    best: tuple[int, int, int] | None = None
    best_length = 0
    for column in range(component.shape[1]):
        rows = np.flatnonzero(component[:, column])
        if rows.size == 0:
            continue
        breaks = np.flatnonzero(np.diff(rows) > 1) + 1
        for run in np.split(rows, breaks):
            if run.size > best_length:
                best_length = int(run.size)
                best = (column, int(run[0]), int(run[-1]))
    return best


def side_edges(
    vertical_edges: np.ndarray,
    mask: np.ndarray | None = None,
    threshold: int = EDGE_THRESHOLD,
    min_run: int = MIN_SIDE_RUN_PX,
    frame_bottom_margin: int = FRAME_BOTTOM_MARGIN_PX,
    close_kernel: tuple[int, int] | None = VERTICAL_CLOSE_KERNEL,
) -> list[SideEdge]:
    """Tall vertical runs of the thresholded edge map that could be a vehicle side.

    Each connected component of the edge mask contributes at most one side edge:
    its longest vertical run, provided that run is at least ``min_run`` rows tall
    and stops clear of the bottom ``frame_bottom_margin`` rows. Returns them
    ordered left to right.
    """
    binary = vertical_edge_mask(vertical_edges, threshold, close_kernel)
    if mask is not None:
        binary = cv2.bitwise_and(binary, mask)
    height = binary.shape[0]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    edges: list[SideEdge] = []
    for index in range(1, count):
        x, y, width, component_height, _ = (int(v) for v in stats[index])
        if component_height < min_run:
            continue
        component = (labels[y : y + component_height, x : x + width] == index).astype(np.uint8)
        run = longest_vertical_run(component)
        if run is None:
            continue
        column, top, bottom = run
        top += y
        bottom += y
        if bottom - top + 1 < min_run:
            continue
        if bottom >= height - frame_bottom_margin:
            continue
        strength = float(vertical_edges[top : bottom + 1, x + column].mean())
        edges.append(SideEdge(column=x + column, top=top, bottom=bottom, strength=strength))
    return sorted(edges, key=lambda edge: edge.column)


def expected_bottom_row(
    width_px: float,
    horizon_row: float,
    camera_height_m: float = CAMERA_HEIGHT_M,
    vehicle_width_m: float = VEHICLE_WIDTH_M,
) -> float:
    """Ground-contact row of a box of ``width_px`` on the road plane."""
    return horizon_row + (camera_height_m / vehicle_width_m) * width_px


def candidate_boxes(
    edges: list[SideEdge],
    min_width: int = MIN_BOX_WIDTH_PX,
    max_width: int = MAX_BOX_WIDTH_PX,
    min_vertical_overlap: float = MIN_VERTICAL_OVERLAP,
    max_bottom_offset_frac: float = MAX_BOTTOM_OFFSET_FRAC,
    side_length_tolerance: tuple[float, float] = SIDE_LENGTH_TOLERANCE,
    horizon_row: float | None = None,
    bottom_tolerance_frac: float = BOTTOM_ROW_TOLERANCE_FRAC,
    camera_height_m: float = CAMERA_HEIGHT_M,
    vehicle_width_m: float = VEHICLE_WIDTH_M,
) -> list[Box]:
    """Pair side edges into candidate vehicle boxes.

    A pair is accepted when the two edges are between ``min_width`` and
    ``max_width`` pixels apart, end on the same ground row, overlap vertically,
    and each is about as long as the box of that apparent width should be tall.
    The box bottom is the lower of the two ends and its height follows from the
    width through ``HEIGHT_WIDTH_RATIO``.
    """
    boxes: list[Box] = []
    for left_index, left in enumerate(edges):
        for right in edges[left_index + 1 :]:
            width = right.column - left.column
            if width < min_width:
                continue
            if width > max_width:
                break

            shorter = min(left.height, right.height)
            if abs(left.bottom - right.bottom) > max(2.0, max_bottom_offset_frac * shorter):
                continue
            overlap = min(left.bottom, right.bottom) - max(left.top, right.top) + 1
            if overlap < min_vertical_overlap * shorter:
                continue

            expected_height = width * HEIGHT_WIDTH_RATIO
            ratios = (left.height / expected_height, right.height / expected_height)
            if not all(side_length_tolerance[0] <= ratio <= side_length_tolerance[1] for ratio in ratios):
                continue

            observed_bottom = max(left.bottom, right.bottom)
            bottom = observed_bottom
            if horizon_row is not None:
                # On the road plane the contact row follows from the apparent
                # width alone, so take it from the geometry and keep the observed
                # edge end only as the check. A side edge often runs on into the
                # shadow under the vehicle, which biases the observed row down.
                predicted_bottom = expected_bottom_row(width, horizon_row, camera_height_m, vehicle_width_m)
                if abs(observed_bottom - predicted_bottom) > max(2.0, bottom_tolerance_frac * width):
                    continue
                bottom = int(round(predicted_bottom))
            top = bottom - int(round(expected_height))
            if top < 0:
                continue
            boxes.append((int(left.column), int(top), int(right.column), int(bottom)))
    return boxes


def box_iou(first: Box, second: Box) -> float:
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes."""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = float((x2 - x1) * (y2 - y1))
    first_area = float(max(0, first[2] - first[0]) * max(0, first[3] - first[1]))
    second_area = float(max(0, second[2] - second[0]) * max(0, second[3] - second[1]))
    union = first_area + second_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def side_support(edge_map: np.ndarray, box: Box, band: int = SIDE_BAND_PX) -> float:
    """Mean vertical-edge support along the left and right sides of ``box``.

    Returns the weaker of the two sides in ``[0, 1]``, because a vehicle needs
    both of them to form a box.
    """
    height, width = edge_map.shape[:2]
    x1, y1, x2, y2 = box
    y1 = max(0, y1)
    y2 = min(height, y2)
    if y2 <= y1:
        return 0.0

    supports = []
    for column in (x1, x2 - 1):
        left = max(0, column - band)
        right = min(width, column + band + 1)
        if right <= left:
            return 0.0
        strip = edge_map[y1:y2, left:right].max(axis=1).astype(np.float64)
        supports.append(float(strip.mean()) / 255.0)
    return min(supports)


def horizontal_support(edge_map: np.ndarray, box: Box, band: int = HORIZONTAL_BAND_PX) -> float:
    """Mean horizontal-edge support along the top and bottom of ``box``.

    Returns the mean of the two edges in ``[0, 1]``. A vehicle box usually shows
    a roof line at its top and a bumper or ground-contact line at its bottom, but
    either can be weak: a dark car against its own shadow loses the bottom edge,
    a car in front of similar tarmac loses the top one. Averaging keeps a box
    that has one of them without rewarding a box that has neither, which is what
    a window or a plate inside a body looks like.
    """
    height, width = edge_map.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1)
    x2 = min(width, x2)
    if x2 <= x1:
        return 0.0

    supports = []
    for row in (y1, y2 - 1):
        top = max(0, row - band)
        bottom = min(height, row + band + 1)
        if bottom <= top:
            return 0.0
        strip = edge_map[top:bottom, x1:x2].max(axis=0).astype(np.float64)
        supports.append(float(strip.mean()) / 255.0)
    return sum(supports) / len(supports)


def interior_contrast(gray: np.ndarray, box: Box, margin: int = CONTRAST_MARGIN_PX) -> float:
    """Absolute grey-level difference between the box interior and the road around it.

    Returns a value in ``[0, 1]``. A vehicle is usually darker or lighter than
    the asphalt it stands on, so a near-zero value marks a box drawn around
    plain road.
    """
    height, width = gray.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0

    inside = gray[y1:y2, x1:x2].astype(np.float64)
    outer_x1 = max(0, x1 - margin)
    outer_y1 = max(0, y1 - margin)
    outer_x2 = min(width, x2 + margin)
    outer_y2 = min(height, y2 + margin)
    ring = gray[outer_y1:outer_y2, outer_x1:outer_x2].astype(np.float64)

    inside_mean = float(inside.mean())
    ring_count = ring.size - inside.size
    if ring_count <= 0:
        return 0.0
    ring_mean = (float(ring.sum()) - float(inside.sum())) / float(ring_count)
    return min(1.0, abs(inside_mean - ring_mean) / 255.0)


def score_box(
    vertical_edges: np.ndarray,
    horizontal_edges: np.ndarray,
    gray: np.ndarray,
    box: Box,
    side_band: int = SIDE_BAND_PX,
    horizontal_band: int = HORIZONTAL_BAND_PX,
    contrast_margin: int = CONTRAST_MARGIN_PX,
) -> float:
    """Combined evidence that ``box`` contains a vehicle, in ``[0, 1]``."""
    sides = side_support(vertical_edges, box, side_band)
    horizontals = horizontal_support(horizontal_edges, box, horizontal_band)
    contrast = interior_contrast(gray, box, contrast_margin)
    return SIDE_WEIGHT * sides + HORIZONTAL_WEIGHT * horizontals + CONTRAST_WEIGHT * contrast


def box_containment(inner: Box, outer: Box) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = float((x2 - x1) * (y2 - y1))
    area = float(max(0, inner[2] - inner[0]) * max(0, inner[3] - inner[1]))
    if area <= 0.0:
        return 0.0
    return intersection / area


def non_max_suppression(
    boxes: list[Box],
    scores: list[float],
    iou_threshold: float = NMS_IOU_THRESHOLD,
    containment_threshold: float = NMS_CONTAINMENT_THRESHOLD,
) -> list[tuple[Box, float]]:
    """Greedy non-maximum suppression, strongest box first.

    A box is dropped when it overlaps a stronger box by more than
    ``iou_threshold``, or when more than ``containment_threshold`` of its own
    area lies inside a stronger box.
    """
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length")
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    kept: list[tuple[Box, float]] = []
    for index in order:
        box = boxes[int(index)]
        dominated = any(
            box_iou(box, other) > iou_threshold or box_containment(box, other) > containment_threshold
            for other, _ in kept
        )
        if not dominated:
            kept.append((box, float(scores[int(index)])))
    return kept


@dataclass
class VehicleEdges:
    """Result of the vehicle-edge stage on one frame."""

    boxes: list[Box]
    scores: list[float]
    side_edges: list[SideEdge]
    vertical_edges: np.ndarray
    horizontal_edges: np.ndarray

    @property
    def detected(self) -> bool:
        """True when at least one vehicle candidate passed the score threshold."""
        return bool(self.boxes)


def frame_scale(width: int, reference_width: int = REFERENCE_WIDTH_PX) -> float:
    """Factor that converts reference-frame pixel sizes to a frame of ``width``."""
    if reference_width <= 0:
        raise ValueError("reference_width must be positive")
    return float(width) / float(reference_width)


def detect_vehicle_edges(
    gray: np.ndarray,
    score_threshold: float = SCORE_THRESHOLD,
    min_width: int | None = None,
    max_width: int | None = None,
    horizon_row: float | None = None,
    camera_height_m: float = CAMERA_HEIGHT_M,
    vehicle_width_m: float = VEHICLE_WIDTH_M,
    bottom_tolerance_frac: float = BOTTOM_ROW_TOLERANCE_FRAC,
) -> VehicleEdges:
    """Detect vehicle candidates in one grayscale frame.

    Returns the surviving boxes, their scores, the side edges they were built
    from and the two edge maps. ``gray`` must be a 2-D ``uint8`` image;
    validation of BGR input belongs to the caller.

    Pixel parameters are defined for a 640-pixel-wide frame and scaled with the
    frame width, so a 1242-pixel-wide KITTI frame is handled with the same
    physical assumptions. ``min_width`` and ``max_width`` override the scaled
    defaults when they are given.

    ``horizon_row`` turns on the road-plane check: a candidate's ground-contact
    row must sit where a box of that apparent width would meet the road, given
    ``camera_height_m`` and ``vehicle_width_m``. Leave it ``None`` for frames
    whose horizon is unknown; the default is the middle row of the frame, which
    is what the synthetic scenes use.
    """
    if gray is None or not isinstance(gray, np.ndarray):
        raise TypeError("gray must be a numpy array")
    if gray.ndim != 2:
        raise ValueError(f"gray must be 2-D, got shape {gray.shape}")
    if gray.dtype != np.uint8:
        raise ValueError(f"gray must have dtype uint8, got {gray.dtype}")

    scale = frame_scale(gray.shape[1])
    if min_width is None:
        min_width = int(round(MIN_BOX_WIDTH_PX * scale))
    if max_width is None:
        max_width = int(round(MAX_BOX_WIDTH_PX * scale))

    vertical, horizontal = oriented_edge_maps(gray)
    mask = vehicle_roi_mask(gray.shape)
    close_rows = max(1, int(round(VERTICAL_CLOSE_KERNEL[0] * scale)))
    edges = side_edges(
        vertical,
        mask,
        min_run=int(round(MIN_SIDE_RUN_PX * scale)),
        frame_bottom_margin=int(round(FRAME_BOTTOM_MARGIN_PX * scale)),
        close_kernel=(close_rows, VERTICAL_CLOSE_KERNEL[1]),
    )
    if horizon_row is None:
        horizon_row = gray.shape[0] / 2.0
    candidates = candidate_boxes(
        edges,
        min_width,
        max_width,
        horizon_row=horizon_row,
        bottom_tolerance_frac=bottom_tolerance_frac,
        camera_height_m=camera_height_m,
        vehicle_width_m=vehicle_width_m,
    )
    scored = [
        (
            box,
            score_box(
                vertical,
                horizontal,
                gray,
                box,
                side_band=max(1, int(round(SIDE_BAND_PX * scale))),
                horizontal_band=max(1, int(round(HORIZONTAL_BAND_PX * scale))),
                contrast_margin=max(2, int(round(CONTRAST_MARGIN_PX * scale))),
            ),
        )
        for box in candidates
    ]
    scored = [(box, score) for box, score in scored if score >= score_threshold]
    kept = non_max_suppression([box for box, _ in scored], [score for _, score in scored])
    return VehicleEdges(
        boxes=[box for box, _ in kept],
        scores=[score for _, score in kept],
        side_edges=edges,
        vertical_edges=vertical,
        horizontal_edges=horizontal,
    )


def draw_vehicles(
    frame: np.ndarray,
    boxes: list[Box],
    scores: list[float] | None = None,
    color: tuple[int, int, int] = BOX_COLOR,
    thickness: int = BOX_THICKNESS,
) -> np.ndarray:
    """Draw vehicle boxes on a copy of ``frame``.

    Single-channel frames are drawn in white for the same reason the lane
    overlay is: a colour triple would collapse to its first component.
    """
    overlay = frame.copy()
    paint = 255 if overlay.ndim == 2 else color
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), paint, thickness)
        if scores is not None and index < len(scores):
            cv2.putText(
                overlay,
                f"{scores[index]:.2f}",
                (x1 + 2, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                paint,
                1,
                cv2.LINE_AA,
            )
    return overlay

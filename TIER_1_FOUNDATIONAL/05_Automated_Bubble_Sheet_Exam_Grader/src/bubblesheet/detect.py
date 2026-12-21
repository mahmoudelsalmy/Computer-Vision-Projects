"""Sheet detection: corner markers, page orientation and perspective rectification.

The sheet carries three square markers and one circular marker at its corners.
Markers are found as dark solid blobs, and the four that enclose every other
blob are taken as the sheet corners: the largest-area quadrilateral over the
convex hull of all dark blobs. That selection is rotation invariant and
ignores stray marks inside the sheet.

The circular marker sits at the page's bottom-left corner. It makes the
orientation recoverable, which four identical squares would not: a sheet
photographed upside down would otherwise grade perfectly and wrongly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import imageops, template

MIN_MARKER_AREA_FRACTION = 0.00010
MAX_MARKER_AREA_FRACTION = 0.0060
MIN_MARKER_EXTENT = 0.60
MIN_MARKER_CIRCULARITY = 0.60
SIZE_TOLERANCE_LOW = 0.60
SIZE_TOLERANCE_HIGH = 1.70
CIRCLE_EXTENT_GAP = 0.08
CIRCLE_EXTENT_MAX = 0.90
MAX_HULL_VERTICES = 60
MARKER_ASPECT = (template.MARKER_CENTERS[1][0] - template.MARKER_CENTERS[0][0]) * template.CANONICAL_WIDTH / (
    (template.MARKER_CENTERS[3][1] - template.MARKER_CENTERS[0][1]) * template.CANONICAL_HEIGHT
)
ASPECT_RANGE = (0.80, 1.20)


class SheetDetectionError(RuntimeError):
    """Raised when the answer sheet cannot be located in an image."""


@dataclass
class Marker:
    """A dark, solid, roughly square or circular blob."""

    center: Tuple[float, float]
    size: float
    extent: float
    circularity: float


@dataclass
class SheetDetection:
    """Result of locating the sheet in a source image."""

    corners: np.ndarray
    method: str
    orientation: str
    page_rotation_deg: int
    aspect: float
    markers: List[Marker] = field(default_factory=list)


load_image = imageops.load_image
to_gray = imageops.to_gray


def find_marker_candidates(gray: np.ndarray) -> List[Marker]:
    """Return dark solid blobs whose size and shape are compatible with a corner marker."""
    mask = imageops.dilate_ink(imageops.binarize(gray), kernel_size=3, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape[:2]
    image_area = float(height * width)
    candidates: List[Marker] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_MARKER_AREA_FRACTION * image_area:
            continue
        if area > MAX_MARKER_AREA_FRACTION * image_area:
            continue
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if box_w < 6 or box_h < 6:
            continue
        if not 0.65 <= box_w / float(box_h) <= 1.55:
            continue
        extent = area / float(box_w * box_h)
        if extent < MIN_MARKER_EXTENT:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < MIN_MARKER_CIRCULARITY:
            continue
        candidates.append(
            Marker(
                center=(x + box_w / 2.0, y + box_h / 2.0),
                size=(box_w + box_h) / 2.0,
                extent=extent,
                circularity=circularity,
            )
        )
    return candidates


def _hull_vertices(points: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(points.reshape(-1, 1, 2).astype(np.float32))
    return hull.reshape(-1, 2)


def _quad_area(quad: np.ndarray) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _largest_quadrilateral(points: np.ndarray) -> Optional[np.ndarray]:
    """Return the four points enclosing the largest area among the given set."""
    vertices = _hull_vertices(points)
    if len(vertices) < 4:
        return None
    if len(vertices) > MAX_HULL_VERTICES:
        centroid = vertices.mean(axis=0)
        keep = np.argsort(np.linalg.norm(vertices - centroid, axis=1))[-MAX_HULL_VERTICES:]
        vertices = vertices[np.sort(keep)]
    best_area = 0.0
    best: Optional[np.ndarray] = None
    for combination in combinations(range(len(vertices)), 4):
        quad = vertices[list(combination)]
        area = _quad_area(quad)
        if area > best_area:
            best_area = area
            best = quad
    return best


def _nearest_marker(candidates: Sequence[Marker], point: np.ndarray) -> Marker:
    distances = [math.hypot(marker.center[0] - point[0], marker.center[1] - point[1]) for marker in candidates]
    return candidates[int(np.argmin(distances))]


def select_markers(candidates: Sequence[Marker], shape: Sequence[int]) -> List[Marker]:
    """Pick the four corner markers: the largest quadrilateral of dark blobs."""
    if len(candidates) < 4:
        raise SheetDetectionError("Fewer than four dark marker-like blobs were found.")
    points = np.array([marker.center for marker in candidates], dtype=np.float32)
    quad = _largest_quadrilateral(points)
    if quad is None:
        raise SheetDetectionError("Dark blobs do not enclose a quadrilateral.")
    selected = [_nearest_marker(candidates, point) for point in quad]
    if len({id(marker) for marker in selected}) != 4:
        raise SheetDetectionError("Could not resolve four distinct corner markers.")
    sizes = [marker.size for marker in selected]
    median = float(np.median(sizes))
    if min(sizes) < SIZE_TOLERANCE_LOW * median or max(sizes) > SIZE_TOLERANCE_HIGH * median:
        raise SheetDetectionError("Corner markers are inconsistent in size.")
    return selected


def order_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return four points ordered top-left, top-right, bottom-right, bottom-left."""
    array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if array.shape[0] != 4:
        raise ValueError("Exactly four corner points are required.")
    sums = array.sum(axis=1)
    diffs = array[:, 1] - array[:, 0]
    ordered = np.array(
        [
            array[int(np.argmin(sums))],
            array[int(np.argmin(diffs))],
            array[int(np.argmax(sums))],
            array[int(np.argmax(diffs))],
        ],
        dtype=np.float32,
    )
    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("Corner points must be four distinct locations.")
    return ordered


def _cyclic_order(points: np.ndarray) -> np.ndarray:
    """Order points by angle around their centroid, giving the perimeter order."""
    centroid = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    return points[np.argsort(angles)]


def _aspect(corners: np.ndarray) -> float:
    width = 0.5 * (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3]))
    height = 0.5 * (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1]))
    if height <= 0:
        raise SheetDetectionError("Degenerate corner quadrilateral.")
    return float(width / height)


def order_markers(markers: Sequence[Marker]) -> Tuple[np.ndarray, str, int]:
    """Return the four markers in page order, plus how the orientation was found.

    The cyclic perimeter order is rotation invariant. The cycle is then rotated
    until the circular marker sits last, which places the markers at the page's
    top-left, top-right, bottom-right and bottom-left corners.
    """
    points = _cyclic_order(np.array([marker.center for marker in markers], dtype=np.float32))
    extents = [marker.extent for marker in markers]
    centres = np.array([marker.center for marker in markers], dtype=np.float32)

    ordered_extents = []
    for point in points:
        index = int(np.argmin(np.linalg.norm(centres - point, axis=1)))
        ordered_extents.append(extents[index])
    ranked = np.argsort(ordered_extents)
    smallest, second = int(ranked[0]), int(ranked[1])
    gap = ordered_extents[second] - ordered_extents[smallest]

    if gap >= CIRCLE_EXTENT_GAP and ordered_extents[smallest] <= CIRCLE_EXTENT_MAX:
        circle_slot = smallest
        orientation = "resolved"
    else:
        circle_slot = 3
        orientation = "assumed"

    rotations = {}
    for shift in range(4):
        candidate = np.roll(points, -(circle_slot - 3 + shift) % 4, axis=0)
        rotations[shift] = (candidate, _aspect(candidate))

    primary, primary_aspect = rotations[0]
    if MARKER_ASPECT * ASPECT_RANGE[0] <= primary_aspect <= MARKER_ASPECT * ASPECT_RANGE[1]:
        rotation_deg = {3: 0, 0: 90, 1: 180, 2: 270}[circle_slot]
        return primary, orientation, rotation_deg

    best_shift = min(rotations, key=lambda key: abs(rotations[key][1] - MARKER_ASPECT))
    best_points, _ = rotations[best_shift]
    return best_points, "assumed", 0


def find_document_outline(gray: np.ndarray) -> Optional[np.ndarray]:
    """Return the four corners of the page outline, used when markers are missing."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(gray.shape[0] * gray.shape[1])
    best: Optional[np.ndarray] = None
    best_area = 0.0
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        area = cv2.contourArea(contour)
        if area < 0.20 * image_area:
            break
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and area > best_area:
            best_area = area
            best = approx.reshape(4, 2).astype(np.float32)
    if best is None:
        return None
    return order_corners(best)


def find_bright_page(gray: np.ndarray) -> Optional[np.ndarray]:
    """Return the quadrilateral of the brightest large region: the sheet of paper.

    A photographed sheet is normally the brightest object in the frame, so the
    convex hull of the bright region follows the page outline even under
    perspective. This covers pages on dark desks, where edge-based outline
    detection is unreliable.
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    image_area = float(gray.shape[0] * gray.shape[1])
    if cv2.contourArea(largest) < 0.15 * image_area:
        return None
    hull = cv2.convexHull(largest)
    perimeter = cv2.arcLength(hull, True)
    if perimeter <= 0:
        return None
    for epsilon in (0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2).astype(np.float32))
    return None


def find_content_box(gray: np.ndarray) -> Optional[np.ndarray]:
    """Return the axis-aligned box around the printed area.

    Last resort for scans where the page fills the frame and neither the
    markers nor a page border is visible.
    """
    mask = imageops.binarize(gray)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    image_area = float(gray.shape[0] * gray.shape[1])
    x0 = y0 = float("inf")
    x1 = y1 = -float("inf")
    for contour in contours:
        if cv2.contourArea(contour) < 0.00001 * image_area:
            continue
        x, y, box_w, box_h = cv2.boundingRect(contour)
        x0, y0 = min(x0, x), min(y0, y)
        x1, y1 = max(x1, x + box_w), max(y1, y + box_h)
    if not np.isfinite([x0, y0, x1, y1]).all():
        return None
    if (x1 - x0) < 0.25 * gray.shape[1] or (y1 - y0) < 0.25 * gray.shape[0]:
        return None
    return order_corners([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def detect_sheet(
    image: np.ndarray,
    manual_corners: Optional[Sequence[Sequence[float]]] = None,
    allow_outline_fallback: bool = True,
) -> SheetDetection:
    """Locate the answer sheet, using markers, manual corners, then the page outline."""
    gray = to_gray(image)
    ink = imageops.binarize(gray)
    if np.count_nonzero(ink) < 0.0005 * ink.size:
        raise SheetDetectionError("The image contains no printed content.")

    if manual_corners is not None:
        corners = order_corners(manual_corners)
        return SheetDetection(
            corners=corners,
            method="manual",
            orientation="assumed",
            page_rotation_deg=0,
            aspect=_aspect(corners),
        )

    try:
        markers = select_markers(find_marker_candidates(gray), gray.shape)
        corners, orientation, rotation_deg = order_markers(markers)
        aspect = _aspect(corners)
        # The marker quad of this template has a fixed aspect. A quad that is
        # far from it did not come from this template's markers, so the marker
        # result is discarded in favour of the page outline.
        if not ASPECT_RANGE[0] <= aspect / MARKER_ASPECT <= ASPECT_RANGE[1]:
            raise SheetDetectionError("Marker quadrilateral does not match the template geometry.")
        return SheetDetection(
            corners=corners,
            method="markers",
            orientation=orientation,
            page_rotation_deg=rotation_deg,
            aspect=aspect,
            markers=markers,
        )
    except SheetDetectionError:
        if not allow_outline_fallback:
            raise

    corners = find_document_outline(gray)
    if corners is not None:
        aspect = _aspect(corners)
        if aspect > 1.05:
            corners = np.roll(corners, -1, axis=0)
            aspect = _aspect(corners)
        return SheetDetection(
            corners=corners,
            method="outline",
            orientation="assumed",
            page_rotation_deg=0,
            aspect=aspect,
        )

    corners = find_bright_page(gray)
    if corners is not None:
        aspect = _aspect(corners)
        if aspect > 1.05:
            corners = np.roll(corners, -1, axis=0)
            aspect = _aspect(corners)
        return SheetDetection(
            corners=corners,
            method="bright_page",
            orientation="assumed",
            page_rotation_deg=0,
            aspect=aspect,
        )

    corners = find_content_box(gray)
    if corners is None:
        raise SheetDetectionError(
            "Could not find the four corner markers, the page outline or the printed area."
        )
    aspect = _aspect(corners)
    if aspect > 1.05:
        corners = np.roll(corners, -1, axis=0)
        aspect = _aspect(corners)
    return SheetDetection(
        corners=corners,
        method="content_box",
        orientation="assumed",
        page_rotation_deg=0,
        aspect=aspect,
    )
    aspect = _aspect(corners)
    if aspect > 1.05:
        corners = np.roll(corners, -1, axis=0)
        aspect = _aspect(corners)
    return SheetDetection(
        corners=corners,
        method="outline",
        orientation="assumed",
        page_rotation_deg=0,
        aspect=aspect,
    )


def rectify(
    image: np.ndarray,
    corners: np.ndarray,
    out_size: Tuple[int, int] = (template.CANONICAL_WIDTH, template.CANONICAL_HEIGHT),
) -> np.ndarray:
    """Warp the marker quadrilateral onto the canonical marker positions.

    The destination is the canonical marker rectangle rather than the page
    border, because the markers sit inside the page. Mapping them exactly keeps
    the rectified image in the template's coordinate frame.
    """
    geometry = template.layout(out_size[0], out_size[1])
    destination = np.float32([marker["center"] for marker in geometry["markers"]])
    matrix = cv2.getPerspectiveTransform(np.float32(corners), destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (out_size[0], out_size[1]),
        flags=cv2.INTER_CUBIC,
        borderValue=(255, 255, 255),
    )


def draw_detection(image: np.ndarray, detection: SheetDetection) -> np.ndarray:
    """Return a copy of the image with the detected quadrilateral drawn on it."""
    canvas = image.copy()
    thickness = max(2, int(round(canvas.shape[1] / 500.0)))
    points = detection.corners.astype(np.int32)
    cv2.polylines(canvas, [points.reshape(-1, 1, 2)], True, (0, 160, 0), thickness, cv2.LINE_AA)
    for index, point in enumerate(points):
        colour = (0, 0, 255) if index == 3 else (255, 0, 0)
        cv2.circle(canvas, (int(point[0]), int(point[1])), thickness * 4, colour, -1, cv2.LINE_AA)
    return canvas

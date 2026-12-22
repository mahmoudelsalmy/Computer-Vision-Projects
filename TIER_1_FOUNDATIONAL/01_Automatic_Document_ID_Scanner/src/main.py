"""Automatic document scanner using classical computer vision.

Usage:
  python src/main.py path/to/photo.jpg
  python src/main.py path/to/photo.jpg --debug
  python src/main.py path/to/photo.jpg --corners "120,80;900,100;880,1200;100,1180"
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np


DEFAULT_MAX_OUTPUT_DIM = 10_000
DEFAULT_MAX_OUTPUT_PIXELS = 40_000_000


def _validate_image(image: np.ndarray) -> tuple[int, int]:
    """Validate a BGR uint8 image and return height, width."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a NumPy array.")
    if image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be a non-empty BGR image with three channels.")
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("Input image must be at least 2 pixels wide and high.")
    if image.dtype != np.uint8:
        raise ValueError("Input image must use uint8 pixel values.")
    return height, width


def _validated_quad(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Validate a finite, distinct, strictly convex quadrilateral."""
    try:
        pts = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Corners must be four finite x,y coordinate pairs.") from exc
    if pts.shape != (4, 2):
        raise ValueError("Exactly four x,y corner points are required.")
    if not np.isfinite(pts).all():
        raise ValueError("Corner coordinates must be finite.")
    if np.unique(pts, axis=0).shape[0] != 4:
        raise ValueError("Corner points must be four distinct locations.")

    center = pts.mean(axis=0)
    cyclic = pts[np.argsort(np.arctan2(pts[:, 1] - center[1],
                                       pts[:, 0] - center[0]))]
    edges = np.roll(cyclic, -1, axis=0) - cyclic
    crosses = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - (
        edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    )
    if np.any(np.abs(crosses) <= 1e-6) or not (
        np.all(crosses > 0) or np.all(crosses < 0)
    ):
        raise ValueError("Corner points must form a non-degenerate convex quadrilateral.")
    area = 0.5 * abs(np.sum(
        cyclic[:, 0] * np.roll(cyclic[:, 1], -1)
        - cyclic[:, 1] * np.roll(cyclic[:, 0], -1)
    ))
    if area <= 1.0:
        raise ValueError("Corner quadrilateral must have non-zero area.")
    return cyclic.astype(np.float32)


def order_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return four valid points in top-left, top-right, bottom-right, bottom-left order."""
    cyclic = _validated_quad(points)
    # The angular order is cyclic in image coordinates. Start at the point nearest
    # the top-left by coordinate sum; this is stable for ordinary document views.
    start = int(np.argmin(cyclic.sum(axis=1)))
    ordered = np.roll(cyclic, -start, axis=0)
    if ordered[1, 0] < ordered[3, 0]:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered.astype(np.float32)


def resize_for_detection(image: np.ndarray, max_dim: int = 1200):
    """Resize a BGR image for detection and return scale to original pixels."""
    height, width = _validate_image(image)
    if not isinstance(max_dim, (int, np.integer)) or max_dim < 2:
        raise ValueError("max_dim must be an integer of at least 2.")
    scale = min(1.0, max_dim / float(max(height, width)))
    if scale < 1.0:
        small = cv2.resize(image, (max(2, round(width * scale)),
                                   max(2, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = image.copy()
    return small, scale


DETECTION_MIN_AREA_FRACTION = 0.04
DETECTION_MIN_EDGE_SUPPORT = 0.35
DETECTION_MIN_CORNER_ANGLE = 25.0
DETECTION_MAX_CORNER_ANGLE = 155.0
DETECTION_APPROX_EPSILONS = (0.01, 0.02, 0.03, 0.05, 0.08)


def _edge_map(image: np.ndarray) -> np.ndarray:
    """Return a dilated edge map combining luminance and per-channel gradients.

    Document borders are not always luminance edges: a white page on a light
    table can be nearly isoluminant while still differing in one colour
    channel, and coloured backgrounds separate more clearly in chroma. The
    union of the luminance edge map and the three per-channel edge maps keeps
    those boundaries available to the contour stage.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    channel_edges = [
        cv2.Canny(cv2.GaussianBlur(image[:, :, index], (5, 5), 0), 30, 90)
        for index in range(3)
    ]
    combined = cv2.bitwise_or(gray_edges, channel_edges[0])
    combined = cv2.bitwise_or(combined, channel_edges[1])
    combined = cv2.bitwise_or(combined, channel_edges[2])
    return cv2.dilate(combined, np.ones((3, 3), np.uint8))


def _candidate_masks(image: np.ndarray, edges: np.ndarray) -> list:
    """Return binary maps whose contours may outline the document.

    Edge maps recover thin borders. Otsu segmentations of a blurred luminance
    or saturation image recover the *region* of a page whose border is broken
    by blur, glare or occlusion, which is the common case in handheld frames:
    the page is a large uniform bright area, and the region mask survives gaps
    that break the edge map into fragments.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blurred)
    median = float(np.median(blurred))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, max(lower + 1, 1.33 * median)))
    kernel = np.ones((3, 3), np.uint8)

    masks = [
        cv2.dilate(cv2.Canny(blurred, 50, 150), kernel, iterations=1),
        cv2.dilate(cv2.Canny(blurred, lower, upper), kernel, iterations=1),
        cv2.dilate(cv2.Canny(enhanced, 50, 150), kernel, iterations=1),
        cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
    ]

    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    smooth_saturation = cv2.GaussianBlur(saturation, (21, 21), 0)
    _, saturation_mask = cv2.threshold(smooth_saturation, 0, 255,
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(cv2.morphologyEx(saturation_mask, cv2.MORPH_CLOSE,
                                  np.ones((7, 7), np.uint8)))

    smooth_gray = cv2.GaussianBlur(gray, (21, 21), 0)
    _, gray_mask = cv2.threshold(smooth_gray, 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(cv2.morphologyEx(gray_mask, cv2.MORPH_CLOSE,
                                  np.ones((7, 7), np.uint8)))
    return masks


def _corner_angles(quad: np.ndarray) -> tuple:
    """Return the smallest and largest interior angle of a quadrilateral, in degrees."""
    angles = []
    for index in range(4):
        previous = quad[(index - 1) % 4]
        current = quad[index]
        following = quad[(index + 1) % 4]
        first = previous - current
        second = following - current
        denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
        if denominator <= 0:
            return 0.0, 180.0
        cosine = float(np.dot(first, second) / denominator)
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    return min(angles), max(angles)


def _edge_support(quad: np.ndarray, support_map: np.ndarray) -> float:
    """Return the fraction of quadrilateral perimeter samples that touch an edge.

    ``support_map`` is the dilated edge map, so one array lookup per sample
    covers the tolerance window.
    """
    samples = []
    for index in range(4):
        start = quad[index]
        end = quad[(index + 1) % 4]
        length = float(np.hypot(*(end - start)))
        count = max(12, int(length / 3.0))
        steps = np.linspace(0.0, 1.0, count)[:, None]
        samples.append(start + steps * (end - start))
    points = np.vstack(samples)
    height, width = support_map.shape[:2]
    columns = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
    rows = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
    return float(support_map[rows, columns].astype(bool).mean())


def _refine_quad(quad: np.ndarray, edge_points: np.ndarray) -> np.ndarray:
    """Snap each side to a line fitted through nearby edge pixels.

    Contour approximations sit on the dilated edge band, which biases corners
    outward by a pixel or two. Fitting a line to the edge pixels along the
    middle of each side and intersecting neighbouring lines removes most of
    that bias. The refined quadrilateral is kept only when it stays convex,
    keeps its area within 20 % and moves no corner further than 15 % of its
    side length, so a bad fit cannot replace a good candidate.
    """
    if edge_points.shape[0] < 40:
        return quad
    lines = []
    for index in range(4):
        start = quad[index]
        end = quad[(index + 1) % 4]
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 8.0:
            return quad
        unit = delta / length
        normal = np.array([-unit[1], unit[0]])
        relative = edge_points - start
        along = relative @ unit
        offset = relative @ normal
        selected = edge_points[(along > 0.12 * length)
                               & (along < 0.88 * length)
                               & (np.abs(offset) <= 2.5)]
        if selected.shape[0] < 12:
            return quad
        vector = cv2.fitLine(selected.astype(np.float32), cv2.DIST_HUBER,
                             0, 0.01, 0.01).ravel()
        lines.append((np.array([vector[2], vector[3]], dtype=np.float64),
                      np.array([vector[0], vector[1]], dtype=np.float64)))

    refined = []
    for index in range(4):
        point_a, direction_a = lines[(index - 1) % 4]
        point_b, direction_b = lines[index]
        matrix = np.array([[direction_a[0], -direction_b[0]],
                           [direction_a[1], -direction_b[1]]])
        if abs(float(np.linalg.det(matrix))) < 1e-6:
            return quad
        scale = np.linalg.solve(matrix, point_b - point_a)
        refined.append(point_a + scale[0] * direction_a)

    refined_quad = np.asarray(refined, dtype=np.float64)
    try:
        refined_quad = order_points(refined_quad).astype(np.float64)
    except ValueError:
        return quad
    if not cv2.isContourConvex(refined_quad.astype(np.float32)):
        return quad
    original_area = abs(float(cv2.contourArea(quad.astype(np.float32))))
    refined_area = abs(float(cv2.contourArea(refined_quad.astype(np.float32))))
    if original_area <= 0 or not 0.8 <= refined_area / original_area <= 1.2:
        return quad
    if float(np.max(np.linalg.norm(refined_quad - quad, axis=1))) > (
            0.15 * np.sqrt(original_area)):
        return quad
    return refined_quad


def find_document_contour(image: np.ndarray) -> Optional[np.ndarray]:
    """Find the most plausible convex four-corner document quadrilateral.

    The detector builds several edge and region maps, turns every large convex
    contour in them into a quadrilateral candidate, rejects candidates whose
    corner angles are implausible for a page, and ranks the rest by how much of
    their perimeter lies on a real image edge, weighted by their size. The
    winning quadrilateral is then snapped to the edge pixels along its sides.

    Returns ``None`` when no candidate is large enough or when the best
    candidate's perimeter does not follow image edges, which is what keeps
    background clutter from being reported as a page.
    """
    height, width = _validate_image(image)
    image_area = height * width
    edges = _edge_map(image)
    support_map = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    candidates = []
    for mask in _candidate_masks(image, edges):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea,
                              reverse=True)[:200]:
            if cv2.contourArea(contour) < DETECTION_MIN_AREA_FRACTION * image_area:
                continue
            hull = cv2.convexHull(contour)
            perimeter = cv2.arcLength(hull, True)
            if perimeter <= 0:
                continue
            for epsilon in DETECTION_APPROX_EPSILONS:
                approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    continue
                try:
                    quad = order_points(approx.reshape(4, 2)).astype(np.float64)
                except ValueError:
                    break
                smallest, largest = _corner_angles(quad)
                if (smallest < DETECTION_MIN_CORNER_ANGLE
                        or largest > DETECTION_MAX_CORNER_ANGLE):
                    break
                area_fraction = abs(float(cv2.contourArea(
                    quad.astype(np.float32)))) / image_area
                if area_fraction < DETECTION_MIN_AREA_FRACTION:
                    break
                support = _edge_support(quad, support_map)
                candidates.append((support * np.sqrt(area_fraction), support, quad))
                break
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, support, best = candidates[0]
    if support < DETECTION_MIN_EDGE_SUPPORT:
        return None
    edge_points = np.column_stack(np.nonzero(edges)[::-1]).astype(np.float64)
    return _refine_quad(best, edge_points)


def parse_manual_corners(value: str) -> np.ndarray:
    """Parse 'x,y;x,y;x,y;x,y' coordinates in original-image pixels."""
    try:
        pairs = value.split(";")
        if len(pairs) != 4:
            raise ValueError
        points = [[float(v.strip()) for v in pair.split(",")] for pair in pairs]
        if any(len(point) != 2 for point in points):
            raise ValueError
        return order_points(points)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "Use exactly four finite x,y pairs: x,y;x,y;x,y;x,y"
        ) from exc


def perspective_warp(
    image: np.ndarray,
    corners: np.ndarray,
    max_output_dim: int = DEFAULT_MAX_OUTPUT_DIM,
    max_output_pixels: int = DEFAULT_MAX_OUTPUT_PIXELS,
) -> np.ndarray:
    """Rectify a document, rejecting invalid geometry and excessive output sizes."""
    _validate_image(image)
    for name, value in (("max_output_dim", max_output_dim),
                        ("max_output_pixels", max_output_pixels)):
        if not isinstance(value, (int, np.integer)) or value < 2:
            raise ValueError(f"{name} must be an integer of at least 2.")

    ordered = order_points(corners)
    height, width = image.shape[:2]
    if (np.any(ordered[:, 0] < 0) or np.any(ordered[:, 0] > width - 1)
            or np.any(ordered[:, 1] < 0) or np.any(ordered[:, 1] > height - 1)):
        raise ValueError("Corner points must lie within the input image bounds.")

    tl, tr, br, bl = ordered
    output_width = int(round(max(np.linalg.norm(br - bl),
                                 np.linalg.norm(tr - tl))))
    output_height = int(round(max(np.linalg.norm(tr - br),
                                  np.linalg.norm(tl - bl))))
    if output_width < 2 or output_height < 2:
        raise ValueError("Detected document has invalid dimensions.")
    if (output_width > max_output_dim or output_height > max_output_dim
            or output_width * output_height > max_output_pixels):
        raise ValueError(
            f"Perspective output ({output_width}x{output_height}) exceeds "
            f"the configured safety limit ({max_output_dim}px per side, "
            f"{max_output_pixels} pixels total)."
        )

    destination = np.array([[0, 0], [output_width - 1, 0],
                            [output_width - 1, output_height - 1],
                            [0, output_height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(image, matrix, (output_width, output_height),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def enhance_document(warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return CLAHE-enhanced color and adaptive-threshold grayscale scans."""
    _validate_image(warped)
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l_channel), a_channel, b_channel)),
                            cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    smallest = min(gray.shape)
    block = min(31, smallest if smallest % 2 else smallest - 1)
    if block < 3:
        raise ValueError("Warped document is too small to threshold.")
    binary = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, 10)
    return enhanced, binary


def scan_document(image: np.ndarray, manual_corners: Optional[np.ndarray] = None,
                  debug: bool = False):
    """Return (color_scan, bw_scan, debug_images, source_corners)."""
    _validate_image(image)
    small, scale = resize_for_detection(image)
    if manual_corners is None:
        detected = find_document_contour(small)
        if detected is None:
            raise RuntimeError(
                "Could not find a four-corner page. Use --corners to select it manually."
            )
        corners = order_points(detected / scale)
    else:
        corners = order_points(manual_corners)
        height, width = image.shape[:2]
        if (np.any(corners[:, 0] < 0) or np.any(corners[:, 0] > width - 1)
                or np.any(corners[:, 1] < 0) or np.any(corners[:, 1] > height - 1)):
            raise ValueError("Corner points must lie within the input image bounds.")

    color = perspective_warp(image, corners)
    enhanced, binary = enhance_document(color)
    debug_images = {}
    if debug:
        view = small.copy()
        cv2.polylines(view, [np.round(corners * scale).astype(np.int32)],
                      True, (0, 255, 0), 3)
        debug_edges = cv2.Canny(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 50, 150)
        debug_images = {"edges": debug_edges, "detected_corners": view}
    return enhanced, binary, debug_images, corners


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write output image: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Detect, rectify and enhance a photographed document."
    )
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("data/output"))
    parser.add_argument("--corners", type=parse_manual_corners,
                        help="Manual original-image corners: x,y;x,y;x,y;x,y")
    parser.add_argument("--debug", action="store_true",
                        help="Save edge and corner-detection previews")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read image: {args.image}")
    try:
        color, binary, debug_images, corners = scan_document(
            image, args.corners, args.debug
        )
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_image(args.output_dir / "scan_color.png", color)
        _write_image(args.output_dir / "scan_bw.png", binary)
        for name, preview in debug_images.items():
            _write_image(args.output_dir / f"{name}.png", preview)
    except OSError as exc:
        parser.error(str(exc))
    print(f"Color scan: {args.output_dir / 'scan_color.png'}")
    print(f"Black-and-white scan: {args.output_dir / 'scan_bw.png'}")
    print("Corners (TL, TR, BR, BL):", np.round(corners, 1).tolist())


if __name__ == "__main__":
    main()

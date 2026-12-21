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


def find_document_contour(image: np.ndarray) -> Optional[np.ndarray]:
    """Find the largest plausible convex four-corner document contour.

    Two edge maps are inspected: the original grayscale image and a locally
    contrast-normalized luminance image. This can recover boundaries with uneven
    illumination while retaining the simple contour-based detector.
    """
    height, width = _validate_image(image)
    image_area = height * width
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    contour_sets = []
    kernel = np.ones((3, 3), np.uint8)
    for source in (gray, enhanced):
        median = float(np.median(source))
        lower = int(max(0, 0.66 * median))
        upper = int(min(255, max(lower + 1, 1.33 * median)))
        for low, high in ((50, 150), (lower, upper)):
            edges = cv2.Canny(source, low, high)
            edges = cv2.dilate(edges, kernel, iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST,
                                           cv2.CHAIN_APPROX_SIMPLE)
            contour_sets.extend(contours)

    candidates = []
    for contour in sorted(contour_sets, key=cv2.contourArea, reverse=True)[:80]:
        area = cv2.contourArea(contour)
        if area < 0.08 * image_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        for epsilon in (0.02, 0.03, 0.015):
            approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            try:
                corners = order_points(approx.reshape(4, 2))
            except ValueError:
                continue
            candidates.append((area, corners))
            break
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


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

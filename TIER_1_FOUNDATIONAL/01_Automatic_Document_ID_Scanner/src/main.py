"""Automatic document scanner using classical computer vision.

Usage:
  python src/main.py path/to/photo.jpg
  python src/main.py path/to/photo.jpg --debug
  python src/main.py path/to/photo.jpg --corners "120,80;900,100;880,1200;100,1180"

The manual corner order can be arbitrary; points are sorted automatically.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np


def order_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return four points in top-left, top-right, bottom-right, bottom-left order."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered = np.array([
        pts[np.argmin(sums)], pts[np.argmin(diffs)],
        pts[np.argmax(sums)], pts[np.argmax(diffs)]
    ], dtype=np.float32)
    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("Corner points must be four distinct locations.")
    return ordered


def resize_for_detection(image: np.ndarray, max_dim: int = 1200):
    """Resize large input for faster detection and return scale to original pixels."""
    h, w = image.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
    else:
        small = image.copy()
    return small, scale


def find_document_contour(image: np.ndarray) -> Optional[np.ndarray]:
    """Find the most plausible convex four-corner document contour."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    image_area = image.shape[0] * image.shape[1]

    candidates = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        area = cv2.contourArea(contour)
        if area < 0.08 * image_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        candidates.append((area, approx.reshape(4, 2)))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def parse_manual_corners(value: str) -> np.ndarray:
    """Parse 'x,y;x,y;x,y;x,y' coordinates in original-image pixels."""
    try:
        points = [[float(v) for v in pair.split(",")] for pair in value.split(";")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use x,y;x,y;x,y;x,y") from exc
    if len(points) != 4 or any(len(p) != 2 for p in points):
        raise argparse.ArgumentTypeError("Exactly four x,y points are required.")
    return order_points(points)


def perspective_warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Apply a four-point perspective transform and preserve estimated page aspect."""
    tl, tr, br, bl = order_points(corners)
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    if width < 2 or height < 2:
        raise ValueError("Detected document has invalid dimensions.")
    destination = np.array([[0, 0], [width - 1, 0],
                            [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), destination)
    return cv2.warpPerspective(image, matrix, (width, height),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def enhance_document(warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a contrast-enhanced color scan and a clean adaptive-threshold scan."""
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l_channel), a_channel, b_channel)),
                            cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    block = min(31, min(gray.shape) if min(gray.shape) % 2 else min(gray.shape) - 1)
    if block < 3:
        raise ValueError("Warped document is too small to threshold.")
    binary = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, 10)
    return enhanced, binary


def scan_document(image: np.ndarray, manual_corners: Optional[np.ndarray] = None,
                  debug: bool = False):
    """Scan an image and return (color_scan, bw_scan, debug_images, source_corners)."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    small, scale = resize_for_detection(image)
    if manual_corners is None:
        detected = find_document_contour(small)
        if detected is None:
            raise RuntimeError("Could not find a four-corner page. Use --corners to select it manually.")
        corners = order_points(detected / scale)
    else:
        corners = order_points(manual_corners)
    color = perspective_warp(image, corners)
    enhanced, binary = enhance_document(color)

    debug_images = {}
    if debug:
        view = small.copy()
        cv2.polylines(view, [np.round(corners * scale).astype(np.int32)], True, (0, 255, 0), 3)
        debug_images = {"edges": cv2.Canny(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 50, 150),
                        "detected_corners": view}
    return enhanced, binary, debug_images, corners


def main():
    parser = argparse.ArgumentParser(description="Detect, rectify and enhance a photographed document.")
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("data/output"))
    parser.add_argument("--corners", type=parse_manual_corners,
                        help="Manual original-image corners: x,y;x,y;x,y;x,y")
    parser.add_argument("--debug", action="store_true", help="Save edge and corner-detection previews")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read image: {args.image}")
    try:
        color, binary, debug_images, corners = scan_document(image, args.corners, args.debug)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    color_path = args.output_dir / "scan_color.png"
    bw_path = args.output_dir / "scan_bw.png"
    cv2.imwrite(str(color_path), color)
    cv2.imwrite(str(bw_path), binary)
    for name, preview in debug_images.items():
        cv2.imwrite(str(args.output_dir / f"{name}.png"), preview)
    print(f"Color scan: {color_path}")
    print(f"Black-and-white scan: {bw_path}")
    print("Corners (TL, TR, BR, BL):", np.round(corners, 1).tolist())


if __name__ == "__main__":
    main()

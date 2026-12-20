"""Feature-based panorama stitching for overlapping campus photographs."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np


def _validate_image(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError(f"{name} must be a non-empty BGR image")
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must use uint8 pixel values")


def estimate_homography(reference: np.ndarray, moving: np.ndarray,
                        max_features: int = 5000, ratio_threshold: float = 0.75,
                        ransac_threshold: float = 4.0):
    """Estimate a moving-to-reference homography using ORB and RANSAC."""
    _validate_image(reference, "reference")
    _validate_image(moving, "moving")
    if max_features < 100 or not 0 < ratio_threshold < 1 or ransac_threshold <= 0:
        raise ValueError("Invalid feature matching or RANSAC parameters")
    orb = cv2.ORB_create(nfeatures=max_features)
    key_ref, desc_ref = orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    key_mov, desc_mov = orb.detectAndCompute(cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY), None)
    if desc_ref is None or desc_mov is None:
        raise RuntimeError("Could not extract enough local features")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_mov, desc_ref, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < ratio_threshold * n.distance]
    if len(good) < 8:
        raise RuntimeError(f"Only {len(good)} reliable matches; at least 8 are required")
    src = np.float32([key_mov[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([key_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_threshold)
    if homography is None or mask is None:
        raise RuntimeError("RANSAC could not estimate a stable homography")
    inliers = int(mask.ravel().sum())
    if inliers < 8:
        raise RuntimeError(f"Homography has only {inliers} inliers")
    return homography, len(good), inliers


def stitch_pair(reference: np.ndarray, moving: np.ndarray,
                max_canvas_pixels: int = 80_000_000):
    """Warp moving into the reference plane and blend overlapping pixels."""
    _validate_image(reference, "reference")
    _validate_image(moving, "moving")
    if max_canvas_pixels <= 0:
        raise ValueError("max_canvas_pixels must be positive")
    homography, matches, inliers = estimate_homography(reference, moving)
    rh, rw = reference.shape[:2]
    mh, mw = moving.shape[:2]
    moving_corners = np.float32([[[0, 0], [0, mh], [mw, mh], [mw, 0]]])
    warped_corners = cv2.perspectiveTransform(moving_corners, homography)[0]
    reference_corners = np.float32([[[0, 0], [0, rh], [rw, rh], [rw, 0]]])[0]
    bounds = np.vstack((warped_corners, reference_corners))
    minimum = np.floor(bounds.min(axis=0)).astype(int)
    maximum = np.ceil(bounds.max(axis=0)).astype(int)
    width, height = (maximum - minimum).tolist()
    if width <= 0 or height <= 0 or width * height > max_canvas_pixels:
        raise ValueError("Estimated panorama canvas is invalid or exceeds pixel limit")
    translation = np.array([[1, 0, -minimum[0]], [0, 1, -minimum[1]],
                            [0, 0, 1]], dtype=np.float64)
    transform = translation @ homography
    warped = cv2.warpPerspective(moving, transform, (width, height))
    ref_canvas = np.zeros_like(warped)
    x, y = -minimum[0], -minimum[1]
    ref_canvas[y:y + rh, x:x + rw] = reference
    moving_mask = cv2.warpPerspective(np.full((mh, mw), 255, np.uint8),
                                       transform, (width, height)) > 0
    ref_mask = np.zeros((height, width), dtype=bool)
    ref_mask[y:y + rh, x:x + rw] = True
    overlap = moving_mask & ref_mask
    panorama = np.zeros_like(warped)
    only_moving = moving_mask & ~overlap
    only_ref = ref_mask & ~overlap
    panorama[only_moving] = warped[only_moving]
    panorama[only_ref] = ref_canvas[only_ref]
    if overlap.any():
        panorama[overlap] = (0.5 * warped[overlap].astype(np.float32)
                             + 0.5 * ref_canvas[overlap].astype(np.float32)).astype(np.uint8)
    return panorama, {"good_matches": matches, "inliers": inliers,
                      "canvas_width": width, "canvas_height": height}


def stitch_images(image_paths: list[str | Path], output_path: str | Path) -> dict:
    if len(image_paths) < 2:
        raise ValueError("At least two input images are required")
    images = []
    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Could not read image: {path}")
        images.append(image)
    panorama = images[0]
    pair_stats = []
    for image in images[1:]:
        panorama, stats = stitch_pair(panorama, image)
        pair_stats.append(stats)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), panorama):
        raise OSError(f"Could not write panorama: {output}")
    return {"output": str(output), "pairs": pair_stats,
            "image_count": len(images), "shape": list(panorama.shape)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch overlapping campus photographs.")
    parser.add_argument("images", nargs="+", help="Images in left-to-right capture order")
    parser.add_argument("-o", "--output", default="data/output/panorama.jpg")
    args = parser.parse_args()
    print(stitch_images(args.images, args.output))


if __name__ == "__main__":
    main()

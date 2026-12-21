# Methodology — Automatic Document & ID Scanner

## 1. Inputs and validation

The scanner accepts a non-empty BGR `uint8` image at least 2 pixels wide and high. A manual quadrilateral must contain exactly four finite, distinct points. Points are ordered cyclically, then checked for strict convexity and non-zero area. Manual points must lie inside the source image.

No dataset is bundled. Use synthetic images or consented, non-sensitive document-like images for evaluation.

## 2. Detection preprocessing

The image is resized so its longest dimension is at most 1200 pixels; detected coordinates are scaled back to the original image. Detection converts the image to grayscale, applies a 5×5 Gaussian blur, and creates a CLAHE-normalized luminance variant.

For both grayscale variants, the detector examines Canny maps generated with fixed thresholds (50/150) and thresholds derived from the image median (0.66/1.33 multipliers, clamped to the 8-bit range). A 3×3 dilation connects nearby edge fragments.

## 3. Boundary selection

Contours from all edge maps are sorted by contour area. The detector considers at most the 80 largest contours and skips contours smaller than 8% of the detection image area. It approximates each remaining contour with Douglas–Peucker at epsilon values 0.02, 0.03, and 0.015 times the contour perimeter. The first convex four-point approximation for each contour is retained; the largest qualifying contour is returned.

This is a heuristic. It does not estimate confidence or guarantee the selected contour is the page. It may fail on clutter, weak edges, blur, occlusion, strong shadows, or page-like background shapes.

## 4. Corner ordering and geometry

Four points are sorted in cyclic order around their centroid and rotated to start at the point with the smallest coordinate sum. The result is checked for finite, unique points, strict convexity, and non-zero area. For ordinary photographed pages this yields the top-left, top-right, bottom-right, bottom-left correspondence used by the warp. Highly rotated shapes may not align with semantic page orientation; manual corner input can still specify the four geometric corners, but does not encode orientation metadata.

## 5. Perspective correction

The output width and height are estimated as the maximum lengths of opposing edges. `cv2.getPerspectiveTransform` computes the homography and `cv2.warpPerspective` rectifies the page with cubic interpolation and replicated border pixels.

Manual coordinates are checked against image bounds. Output is rejected if either side exceeds 10,000 pixels or if the total exceeds 40,000,000 pixels. These limits prevent accidental oversized allocations and can be overridden by callers of `perspective_warp`.

## 6. Enhancement

The rectified image is converted to LAB. CLAHE (clip limit 2.0, 8×8 tile grid) is applied to the L channel only, then converted back to BGR. A separate grayscale result is blurred with a 3×3 Gaussian kernel and thresholded using adaptive Gaussian thresholding. The odd block size is at most 31 and is reduced for small outputs; output dimensions below 3 pixels are rejected.

Enhancement improves local contrast for many page images but may also emphasize texture, shadows, and noise.

## 7. Validation and reporting

The unit tests use generated pages and cover corner ordering, a normal automatic scan, malformed and degenerate geometry, invalid images, out-of-bounds manual points, no-document failure, blur behavior, and output safety limits.

## 8. Synthetic benchmark and measured results

`scripts/benchmark.py` implements a reproducible benchmark with exact ground truth. A case is generated as follows: a page-like image (border, heading, text lines, table) is rendered at 620×860 and projected onto a 900×1200 canvas by a homography that combines a scale of 0.56–0.86, a rotation of ±12°, and per-corner jitter of up to 4.5 % of the shorter page side. The background carries a linear gradient and 8–20 unrelated shapes. The composite is then multiplied by a linear illumination ramp with amplitude 0.10–0.34, receives Gaussian sensor noise, and is re-encoded as JPEG at a quality between 55 and 90. The projected page corners are stored as ground truth before detection runs.

Every case is scored on four quantities: whether a quadrilateral was returned; corner localisation error (mean Euclidean distance between the four corners after correspondence is chosen to minimise total distance, so the measure does not depend on the detector's corner ordering); IoU against the ground truth, computed exactly by Sutherland–Hodgman clipping of the two convex quadrilaterals; and the wall-clock time of the complete pipeline. A case is a success when the detector returns a quadrilateral with IoU ≥ 0.50.

With seed 20261220 over 120 cases the detector returned a quadrilateral in 120 cases, succeeded in 120, and reached a mean corner error of 6.14 px, a median of 2.33 px, a mean IoU of 0.9719 and a mean runtime of 31.85 ms per image. The error distribution is heavy-tailed: the 90th percentile is 20.24 px and the worst case 46.41 px. Those cases fail by merging a background object that touches the page into the selected contour, which enlarges the quadrilateral while keeping most of the page inside it.

This is a synthetic benchmark with known ground truth. It uses rendered pages with crisp edges and no motion blur, defocus, occlusion, folded paper, or specular highlights, and no real-world document corpus was evaluated. It is a reproducible regression baseline, not a field-accuracy claim, and a 100 % detection rate on it does not discriminate between a strong and a mediocre detector. OCR character error rate and document-type classification were not measured.

## Known limitations

The detector ranks qualifying candidates by contour area only. It can choose a background quadrilateral instead of the page, and background clutter touching the page enlarges the selected contour. It does not estimate blur or provide a confidence score. Corner ordering assumes ordinary page orientation. Manual selection, Hough-line fitting, batch PDF export, real-world dataset evaluation and dataset-based tuning are not implemented.

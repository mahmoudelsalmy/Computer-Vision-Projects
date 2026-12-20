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

Dataset evaluation should use a documented set with varied perspective, scale, background, illumination, and blur. Keep capture sessions or near-duplicate frames together when splitting data. If ground-truth corners are available, report normalized corner error; report detection success only after inspecting the selected boundaries against annotations. OCR character error rate and processing time are optional measurements. No dataset results or performance metrics are claimed here.

## Known limitations

The detector ranks qualifying candidates by contour area only. It can choose a background quadrilateral instead of the page. It does not estimate blur or provide a confidence score. Corner ordering assumes ordinary page orientation. Manual selection, Hough-line fitting, batch PDF export, and dataset-based tuning are not implemented.

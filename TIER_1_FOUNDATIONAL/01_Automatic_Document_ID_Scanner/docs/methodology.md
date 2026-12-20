# Methodology — Automatic Document & ID Scanner

## 1. Image acquisition
Capture 30–50 document-like images. Vary perspective, scale, background texture and illumination. Keep a record of image dimensions and acquisition conditions. Use synthetic or consented non-sensitive documents.

## 2. Preprocessing
- Resize a working copy to a maximum dimension to reduce computation.
- Convert BGR to grayscale.
- Apply a 5×5 Gaussian blur to reduce sensor noise.
- Apply Canny edge detection (initial thresholds: 50 and 150).
- Dilate edges slightly to connect nearby boundary fragments.

## 3. Document boundary detection
Sort contours by area and inspect the largest candidates. Approximate each contour with Douglas–Peucker using epsilon = 0.02 × perimeter. Keep convex quadrilaterals above 8% of the image area and choose the largest candidate. This is a baseline heuristic; tune it on the collected validation images.

## 4. Corner ordering
Sort the four points into top-left, top-right, bottom-right and bottom-left using coordinate sums and differences. Convert points from the resized detection image back to original-image pixel coordinates.

## 5. Perspective transform
Compute output width and height from the maximum lengths of opposing edges. Map the source quadrilateral to a rectangle with `cv2.getPerspectiveTransform`, then rectify using `cv2.warpPerspective`.

## 6. Enhancement
Convert the rectified image to LAB. Apply CLAHE to the luminance channel only, preserving chromatic channels. Convert back to BGR. Generate a separate grayscale adaptive-threshold result using a Gaussian local threshold (initial block size 31, C = 10).

## 7. Validation protocol
Split images by capture session/background, not random near-duplicate frames. Inspect every output and report:
- Detection success rate = correctly detected pages / total test images.
- Corner error, if ground-truth corners are annotated: mean Euclidean corner distance normalized by image diagonal.
- OCR character error rate, if OCR is evaluated.
- Processing time per image.
- Failure categories: no detection, wrong quadrilateral, clipped page, glare, shadows and blur.

## 8. Experiment log

| Run | Dataset | Parameters | Detection success | Normalized corner error | Notes |
|---|---|---|---|---|---|
| Not run | Awaiting real test images | Canny 50/150; contour epsilon 0.02P; area 8% | — | — | Do not report fabricated results. |

## Known limitations
Contour-based detection is sensitive to weak page/background contrast, occlusion, severe folds and clutter. Manual-corner mode is available as a fallback. Hough-line intersection and batch PDF export remain future extensions.

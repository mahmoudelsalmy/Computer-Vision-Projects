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

The unit tests use generated pages and cover corner ordering, a normal automatic scan, malformed and degenerate geometry, invalid images, out-of-bounds manual points, no-document failure, blur behavior, and output safety limits. A second file covers the real-data helpers: metadata parsing, clip and stride selection, the visibility filter, checksum verification, a full extraction from a small local archive, and the scoring functions. Tests never download the dataset and never need a frame from it.

## 8. Synthetic benchmark and measured results

`scripts/benchmark.py` implements a reproducible benchmark with exact ground truth. A case is generated as follows: a page-like image (border, heading, text lines, table) is rendered at 620×860 and projected onto a 900×1200 canvas by a homography that combines a scale of 0.56–0.86, a rotation of ±12°, and per-corner jitter of up to 4.5 % of the shorter page side. The background carries a linear gradient and 8–20 unrelated shapes. The composite is then multiplied by a linear illumination ramp with amplitude 0.10–0.34, receives Gaussian sensor noise, and is re-encoded as JPEG at a quality between 55 and 90. The projected page corners are stored as ground truth before detection runs.

Every case is scored on four quantities: whether a quadrilateral was returned; corner localisation error (mean Euclidean distance between the four corners after correspondence is chosen to minimise total distance, so the measure does not depend on the detector's corner ordering); IoU against the ground truth, computed exactly by Sutherland–Hodgman clipping of the two convex quadrilaterals; and the wall-clock time of the complete pipeline. A case is a success when the detector returns a quadrilateral with IoU ≥ 0.50.

With seed 20261220 over 120 cases the detector returned a quadrilateral in 120 cases, succeeded in 120, and reached a mean corner error of 6.14 px, a median of 2.33 px, a mean IoU of 0.9719 and a mean runtime of 31.85 ms per image. The error distribution is heavy-tailed: the 90th percentile is 20.24 px and the worst case 46.41 px. Those cases fail by merging a background object that touches the page into the selected contour, which enlarges the quadrilateral while keeping most of the page inside it.

This is a synthetic benchmark with known ground truth. It uses rendered pages with crisp edges and no motion blur, defocus, occlusion, folded paper, or specular highlights. It is a reproducible regression baseline, not a field-accuracy claim, and a 100 % detection rate on it does not discriminate between a strong and a mediocre detector. OCR character error rate and document-type classification were not measured.

## 9. Real-data evaluation: SmartDoc 2015 Challenge 1

The synthetic benchmark cannot show how the detector behaves on photographs, so the same pipeline is also scored on real frames. The SmartDoc 2015 Challenge 1 collection is 24,889 frames from 150 handheld captures of printed pages, taken with a tablet on five backgrounds, with the page quadrilateral annotated in every frame. It is licensed CC BY 4.0 and is not committed to this repository.

`scripts/fetch_smartdoc.py` streams the 1.0 GB archive once, verifies its published SHA-256, and keeps a bounded subset: one document of each of the six types (`*001`) on all five backgrounds, every tenth frame of a clip considered as a candidate, and within each clip the fully visible frames spread evenly, five per clip. A frame is kept only when its annotated page lies entirely inside the image, because a corner outside the frame cannot be localised. The selection is deterministic and uses no random seed; the resulting manifest records the licence, the attribution, the archive checksum and the exact frames.

`scripts/evaluate_real.py` applies the metrics of section 8 unchanged: detection, corner localisation error after distance-minimising correspondence, IoU by convex clipping, and wall-clock runtime of the whole pipeline. Over 150 frames from 30 clips the detector returned a quadrilateral in 52 frames (34.7 %), succeeded in 51 (34.0 %), and on the successful frames reached a mean corner error of 3.77 px (median 3.74 px, 90th percentile 5.40 px) and a mean IoU of 0.9622. Runtime is 35.5 ms per 1920×1080 frame, against 31.9 ms for the smaller synthetic canvas.

The misses are not evenly distributed. On background03, a dark red surface, the page was found in 24 of 30 frames; on background01 (light wood) and background02 (a desk with a hard window shadow) in 11 and 16; on background04, a plain light table where the white page has almost no edge contrast, in 0 of 30; and on background05, a cluttered desk with a cable, markers, a mug and a magazine over and beside the page, in 1 of 30, where the returned quadrilateral was the CD case at IoU 0.00. Only 7 of the 98 misses are frames whose annotated page covers less than the 8 % area floor, so the floor does not explain the detection loss: the page edge is not being extracted. When the page is found, its geometry is as accurate as in the synthetic set.

The collection annotates the page outline only, so rectification and enhancement quality on real frames were not measured and no OCR was run. The subset is 150 frames from 30 of the 150 clips and excludes frames in which the page leaves the image, so the rates depend on that selection.

## Known limitations

The detector ranks qualifying candidates by contour area only. It can choose a background quadrilateral instead of the page, and background clutter touching the page enlarges the selected contour. It does not estimate blur or provide a confidence score. Corner ordering assumes ordinary page orientation. On real frames it finds the page in 34.7 % of the 150-frame subset, and it fails completely on a low-contrast background. Manual selection, Hough-line fitting, batch PDF export, rectification quality measurement against a reference scan, and dataset-based tuning are not implemented.

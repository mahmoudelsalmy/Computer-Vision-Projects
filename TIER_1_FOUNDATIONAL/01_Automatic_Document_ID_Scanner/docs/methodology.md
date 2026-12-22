# Methodology — Automatic Document & ID Scanner

## 1. Inputs and validation

The scanner accepts a non-empty BGR `uint8` image at least 2 pixels wide and high. A manual quadrilateral must contain exactly four finite, distinct points. Points are ordered cyclically, then checked for strict convexity and non-zero area. Manual points must lie inside the source image.

No dataset is bundled. Use synthetic images or consented, non-sensitive document-like images for evaluation.

## 2. Detection preprocessing

The image is resized so its longest dimension is at most 1200 pixels; detected coordinates are scaled back to the original image. Detection converts the image to grayscale, applies a 5×5 Gaussian blur, and creates a CLAHE-normalized luminance variant.

Seven binary maps are built from that image and used as contour sources:

1. Canny on the blurred grayscale image with fixed thresholds (50/150), dilated by 3×3 to connect nearby fragments.
2. Canny on the same image with thresholds derived from the median (0.66/1.33 multipliers, clamped to the 8-bit range), dilated by 3×3.
3. Canny on the CLAHE-normalized luminance image at 50/150, dilated by 3×3.
4. The union of Canny maps from the three colour channels, closed with a 5×5 kernel. A white page on a light table can be nearly isoluminant while still differing in one channel, so this map keeps borders the luminance map loses.
5. Otsu threshold of the luminance channel blurred with a 21×21 Gaussian, closed with 7×7.
6. Otsu threshold of the saturation channel blurred with a 21×21 Gaussian, closed with 7×7.
7. The union of all edge maps above, closed with a 5×5 kernel.

Maps 5 and 6 are region maps rather than edge maps. They recover the *area* of a page whose border is broken into fragments by blur, glare or an object lying on it: on a handheld capture the page is a large uniform bright region, and a region mask survives gaps that split an edge map.

## 3. Boundary selection

Each map is scanned for contours, considering at most the 200 largest per map and skipping contours smaller than 4 % of the detection image area. Each contour is reduced to its convex hull and approximated with Douglas–Peucker at epsilon values 0.01, 0.02, 0.03, 0.05 and 0.08 times the hull perimeter. The first approximation with four vertices becomes a candidate when it is convex, its interior angles all lie between 25° and 155°, and its area is at least 4 % of the image.

Candidates are ranked by `edge_support × sqrt(area_fraction)`, where `edge_support` is the fraction of perimeter samples that fall on a pixel of a dilated union edge map. Ranking on edge support instead of area alone is what stops a large background rectangle from outranking the page: a page border lies on real image edges along its whole length, while a texture or shadow boundary usually does not. If the best candidate's edge support is below 0.35, the detector reports no document rather than returning a shape that is not a page.

The winning quadrilateral is then refined: for each side, the edge pixels within 2.5 px of the line and between 12 % and 88 % of its length are fitted with a Huber-weighted line, and neighbouring fitted lines are intersected to give new corners. The refinement is kept only when the result stays convex, keeps its area within 20 % and moves no corner further than 15 % of the side length, so a bad fit cannot replace a good candidate. This removes the outward bias introduced by dilating the edge band.

This remains a heuristic. It does not estimate blur, and it assumes the page is the shape with the strongest edge-supported convex outline. It fails when the page outline is genuinely broken, which is the cluttered-desk case in section 9.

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

With seed 20261220 over 120 cases the detector returned a quadrilateral in 120 cases, succeeded in 120, and reached a mean corner error of 2.66 px, a median of 0.24 px, a mean IoU of 0.9855 and a mean runtime of 92.4 ms per image (OpenCV 5.1.0, Python 3.10.12, CPU). The median dropped from 2.33 px on the previous single-source detector mainly because of the corner refinement. The error distribution is still heavy-tailed: the 90th percentile is 2.95 px but the 95th is 22.09 px and the worst case 27.88 px, and 10 of 120 cases exceed 20 px. Those cases fail by merging a background edge that touches the page into the selected quadrilateral, which enlarges it while keeping most of the page inside. Runtime roughly doubled against the previous detector, which is the cost of the five extra maps.

This is a synthetic benchmark with known ground truth. It uses rendered pages with crisp edges and no motion blur, defocus, occlusion, folded paper, or specular highlights. It is a reproducible regression baseline, not a field-accuracy claim, and a 100 % detection rate on it does not discriminate between a strong and a mediocre detector. OCR character error rate and document-type classification were not measured.

## 9. Real-data evaluation: SmartDoc 2015 Challenge 1

The synthetic benchmark cannot show how the detector behaves on photographs, so the same pipeline is also scored on real frames. The SmartDoc 2015 Challenge 1 collection is 24,889 frames from 150 handheld captures of printed pages, taken with a tablet on five backgrounds, with the page quadrilateral annotated in every frame. It is licensed CC BY 4.0 and is not committed to this repository.

`scripts/fetch_smartdoc.py` streams the 1.0 GB archive once, verifies its published SHA-256, and keeps a bounded subset: one document of each of the six types (`*001`) on all five backgrounds, every tenth frame of a clip considered as a candidate, and within each clip the fully visible frames spread evenly, five per clip. A frame is kept only when its annotated page lies entirely inside the image, because a corner outside the frame cannot be localised. The selection is deterministic and uses no random seed; the resulting manifest records the licence, the attribution, the archive checksum and the exact frames.

`scripts/evaluate_real.py` applies the metrics of section 8 unchanged: detection, corner localisation error after distance-minimising correspondence, IoU by convex clipping, and wall-clock runtime of the whole pipeline. Over 150 frames from 30 clips the detector returned a quadrilateral in 120 frames (80.0 %), succeeded in 106 (70.7 %), and on the successful frames reached a mean corner error of 4.99 px (median 2.34 px, 90th percentile 8.97 px, worst 55.00 px) and a mean IoU of 0.8904 (median 0.9865). Runtime is 71.2 ms per 1920×1080 frame, against 92.4 ms for the smaller synthetic canvas. The previous single-source detector reached 34.7 % detection and 34.0 % success on the same frames.

Per background, detection is 28 of 30 on the light wooden table (36.7 % before), 30 of 30 on the desk with the hard window shadow (53.3 % before), 30 of 30 on the dark red surface (80.0 % before), 26 of 30 on the plain light table (0 of 30 before) and 6 of 30 on the cluttered desk (3.3 % before, and none of the six is the page). The two changes responsible are the region masks, which recover the page area where the edge map is broken, and edge-support ranking, which no longer prefers a large background rectangle.

The cluttered desk remains unsolved. There the sheet is partly covered by a highlighter and a marker, a cable crosses it, and the stack of sheets beneath it has almost the same colour, so neither the edge maps nor the region masks produce a closed page outline. A line-based or model-based detector would be needed; threshold tuning does not fix it.

The collection annotates the page outline only, so rectification and enhancement quality on real frames were not measured and no OCR was run. The subset is 150 frames from 30 of the 150 clips and excludes frames in which the page leaves the image, so the rates depend on that selection.

## Known limitations

Candidates are ranked by edge support and size, not by an estimated probability, so the detector does not provide a calibrated confidence score. Background edges that touch the page can still enlarge the selected quadrilateral, which is the synthetic error tail. It does not estimate blur. Corner ordering assumes ordinary page orientation. On real frames it finds the page in 80.0 % of the 150-frame subset and succeeds at IoU ≥ 0.50 in 70.7 %; the cluttered-desk background still fails completely, and the plain light table succeeds in 20 of 30 frames where the page shadow can be mistaken for the page edge. Manual selection, Hough-line fitting, batch PDF export, rectification quality measurement against a reference scan, and dataset-based tuning are not implemented.

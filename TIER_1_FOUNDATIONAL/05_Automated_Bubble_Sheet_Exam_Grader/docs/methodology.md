# Methodology — Automated Bubble-Sheet Exam Grader

## 1. Template first

The grading geometry is defined once, in normalized page coordinates
(`src/bubblesheet/template.py`), and used by three consumers: the renderer that produces the
printable PDF, the rectification target, and the grid cells that are scored. A printed sheet
therefore cannot disagree with the code, and a test asserts that the committed PNG is exactly
what the renderer produces.

The page is A4 at 300 dpi for printing and is rectified to 1240 x 1754 (A4 at 150 dpi). Four
corner markers of 4 percent of the page width sit 7 percent in from the edges. Three are
squares; the bottom-left is a circle. The circle is what makes the sheet's orientation
recoverable: four identical squares are unchanged by a 180 degree rotation, which would let an
upside-down sheet grade perfectly and wrongly.

## 2. Detection

Dark solid blobs are extracted from an Otsu mask of the blurred grayscale image and filtered by
area fraction, aspect ratio, bounding-box fill (extent) and circularity. The corner markers are
then chosen as the four blobs enclosing the largest quadrilateral over the convex hull of all
blob centres. Every other blob (bubble rings, printed text, filled marks) lies inside that
quadrilateral, so the selection is rotation invariant and unaffected by stray marks.

Fallbacks, tried in order when the markers are missing or inconsistent: the page outline from
Canny edges, the bright-page region from an Otsu mask of the paper, and the bounding box of the
printed area. Each is reported as the detection method so a run says how it found the sheet.

## 3. Rectification

The marker quadrilateral is warped onto the canonical marker centres rather than the page
corners, because the markers sit inside the page; mapping them exactly preserves the template's
coordinate frame. Orientation is taken from the circular marker: the cyclic perimeter order of
the four markers is rotated until the circle is last, which puts them at the page's top-left,
top-right, bottom-right and bottom-left corners. The detected page rotation (0, 90, 180, 270) is
reported.

## 4. Ink measurement

Adaptive thresholding was the first attempt and it failed measurably: inside a filled bubble the
local mean is also dark, so the disc centre is not classified as ink and a filled bubble scored
0.12–0.29 fill instead of ~0.9. The pipeline now divides the image by a heavily blurred copy of
itself (sigma = 3 percent of the long side), which flattens the illumination gradient, and then
applies one global threshold. Paper normalizes to about 1.0 and ink to about 0.15, so the same
threshold works across shadows and vignetting.

Fill is the fraction of dark pixels inside the central 72 percent of each bubble's radius, which
excludes the printed ring. The grid is then re-located: bubble-sized circular contours are
matched to the expected cells, and if at least 90 percent of cells match within 0.35 of a cell
pitch, the detected centres are used instead of the template centres.

## 5. Decision

The strongest bubble above `min_fill` is the answer. A second bubble that is also above
`min_fill` and within `review_ratio` of the strongest marks the question ambiguous: it is
flagged for review and excluded from the score rather than resolved by guesswork. A question
whose strongest bubble is below `min_fill` is blank.

## 6. Evaluation design

Two experiments, reported separately because they answer different questions.

**Generated sheets.** Filled copies of the committed template, with known answers. The clean set
is rendered and filled; the captured set adds perspective, rotation, uneven lighting, a shadow,
blur, sensor noise, JPEG compression and downscaling to roughly 1000 px. Measured: detection
rate, orientation resolution, grid refinement rate, per-question accuracy, blank accuracy,
multiple-mark flag recall, review rate, sheet score error and runtime. Seeds 100–123 are used for
the captured set and 200–211 for the clean set; the thresholds were calibrated on seeds 0–9 and
the calibration block is disjoint from both.

**Third-party photographs.** The public sample images from the OMRChecker project use several
other answer-sheet layouts and have no answer key, so only detection and rectification are
measured. OMRChecker carries a single repository licence, the MIT licence (Copyright (c)
2024-present Udayraj Deshmukh and other contributors), and no separate licence for the sample
photographs, which are community-contributed scans of real answer sheets. Because a scan can
carry a student's name or roll number, `evaluation/fetch_real_photos.py` downloads nothing unless
`--accept-identifier-risk` is passed, `run_evaluation.py` only runs the phase when `--real-dir` is
given, and neither the photographs nor crops of them are committed to this repository.
Rectification correctness cannot be computed without a reference, so each rectified output was
inspected against its original and the verdict recorded in `evaluation/real_photo_labels.json`
(whole sheet captured, upright, no skew; and separately whether the text reads the right way up).

## Experiment log

| Run | Data | Parameters | Metric | Result |
|---|---|---|---|---|
| 1 | Generated, clean, 12 sheets (seeds 200–211) | min_fill 0.30, review_ratio 0.60 | Question accuracy / score error | 100.00% / 0.0 |
| 2 | Generated, captured, 24 sheets (seeds 100–123) | min_fill 0.30, review_ratio 0.60 | Question accuracy / score error | 100.00% / 0.0 |
| 3 | Generated, captured, 10 sheets (seeds 0–9) | sweep 0.20–0.45 x 0.40–0.80 | Question accuracy | 100% for all 30 pairs (saturated) |
| 4 | OMRChecker photographs, 30 images | defaults | Detection / geometry / orientation | 30/30, 26/30, 25/30 |

Machine: Python 3.10, OpenCV 5.1, NumPy 2.2, no GPU. Runtime is per sheet on that machine and
includes image loading, detection, rectification, grid refinement, scoring and the overlay.

## Failure cases observed

- Two photographs from the OMRChecker set (Sandeep-1507 `omr-1`, `omr-3`) contain several
  panels separated by printed rules; the marker detector picked panel corners, so the
  rectification is a crop of one panel rather than the page.
- One survey photograph (`DomBrzezinski/omr_survey_1`) produced a zoomed crop of two bubble
  columns for the same reason.
- One landscape 20-question sheet (`celin-mampilly/MobileCamera/sheet1`) was reduced to a narrow
  strip by the bright-page fallback.
- One landscape questionnaire (`ibrahimkilic/yes_no_questionnarie`) is rectified correctly but
  rotated 90 degrees, because orientation is only recoverable from this template's markers.

## Reproducing

See the Results section of the README. The evaluation writes `docs/results/metrics.json`, which
holds every per-sheet and per-image record behind the summary numbers.

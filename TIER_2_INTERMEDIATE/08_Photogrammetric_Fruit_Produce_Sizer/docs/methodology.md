# Methodology — Photogrammetric Fruit & Produce Sizer

## Problem

A single photograph of produce on a flat surface. The goal is the physical size
of each item, in millimetres, without assuming a particular camera distance,
camera orientation or in-plane rotation.

## Method

### 1. Plane calibration

A printed marker of known side length `L` lies on the same plane as the produce.
Its four corners are located in the image, with sub-pixel refinement, and the
metric points `(0,0), (L,0), (L,L), (0,L)` are mapped onto them. The result is a
homography `H` from the marker's metric frame to image pixels.

The choice of homography over a scalar scale is the central decision. A scalar
scale `s = L / L_px` is correct only if the plane is parallel to the image plane.
Under a tilt `θ` about an in-plane axis, lengths along the tilt direction are
foreshortened by `cos θ` at the centre of the view, so a scalar scale
over-estimates them by `1 / cos θ` (14% at 30°, 56% at 50°). The homography
removes this exactly, for any point on the plane, provided the four corners are
located accurately.

### 2. Rectification

The image is warped onto a top-down metric view of the plane. A rectified pixel
spans `1 / px_per_mm` millimetres along the plane axes, so lengths measured in
the rectified image are already metric. Working in rectified space also makes
every spatial parameter resolution-independent: morphological kernel sizes and
area thresholds are specified in millimetres and behave identically at any camera
distance and any tilt.

The rectified image covers the whole plane region visible in the input. At a
steep tilt that region is a long trapezoid, so the pixel density is reduced until
the longer side fits a pixel budget (4000 px by default) rather than clipping the
content. The effective density is returned and used for all downstream
measurements.

### 3. Tilt estimate

The local affine part of `H` at the marker centre has singular values in the ratio
`cos θ`, where `θ` is the angle between the plane and the image plane. This is
exact under orthographic projection and a good approximation for a narrow field of
view. It is reported per image as a diagnostic. It does not affect the
measurement, which uses the full homography.

### 4. Segmentation

Produce is isolated by hue ranges in HSV, with five colour profiles covering
common fruit colours and a documented option to add or remove them. The
reference marker is masked out so it can never be measured as an item.

Two morphological passes with elliptical kernels measured in millimetres remove
specks and close pinholes. Items that touch are separated with a watershed whose
seeds are the connected regions of the upper half of the distance transform: a
convex item keeps one connected ridge, while two touching items are separated by
a saddle below that level.

Contours are then filtered by area in square millimetres and by solidity, the
ratio of contour area to convex-hull area.

### 5. Measurement

Each accepted contour is reduced to its minimum-area rectangle on the metric
plane. For an ellipse or a rectangle this recovers the true axes; width is the
longer side, height the shorter. Equivalent diameter is computed from the area,
and the centroid is reported in plane coordinates so results from different
images of the same scene can be compared.

## Evaluation

Real measurement accuracy requires ground truth, so the primary evaluation is a
synthetic benchmark with exact ground truth (`scripts/benchmark.py`).

Each case renders a plane in millimetres at 6 px/mm: a light textured background,
a printed ArUco marker placed where it stays inside the frame, and one to four
ellipses of known major and minor axes in a produce colour with shading and
noise. The plane is projected through a pinhole camera at a chosen tilt and
azimuth, then given an illumination gradient, a per-channel colour gain, blur and
sensor noise. In 45% of cases a neutral-coloured ellipse is drawn over part of
one item.

Ground truth is the item's true axes in millimetres, which is exact by
construction and independent of the projection. Measurements are matched to
ground truth by nearest centroid in plane coordinates, with a 25 mm radius.

Reported metrics: reference detection rate, corner localisation error, item
recall, false positives, mean absolute error and mean absolute percentage error
of width and height, and the same split by true tilt and by occlusion.

The scalar-scale baseline runs on the same images. Because a scalar model has no
plane frame, its detections are matched to ground truth through the render
geometry; matching assigns identities only and does not touch the measured
lengths.

### Real photographs

The synthetic benchmark is the only evaluation with numbers. A real-data
counterpart was searched for on 21 December 2026 across the Hugging Face dataset
index, Zenodo, DataCite, the CSUC Dataverse, Dryad, ScienceDB, GitHub and the
fruit-sizing literature, looking for real photographs of produce on a plane with
a reference of known physical size in frame and per-item measured sizes under a
licence that permits derived figures. Six candidate datasets were examined and
rejected, each for a stated reason; `docs/real-data.md` records the search terms,
the licence as stated at each source, the download attempt and the reason.

The gap is closed by the owner's own captures rather than by a published dataset.
`docs/real-data.md` carries a ten-minute capture protocol: a printed 50 mm ArUco
marker on a matte surface, eight to ten items measured with a caliper, one item
per frame. `scripts/evaluate_capture.py` reads those photographs and the
measurement CSV, runs the pipeline on each frame, takes the largest detected
region as the photographed item, and reports per-item errors, mean and median
absolute error, MAPE and bias in `docs/results/real_capture.json` and
`docs/results/real_capture.md`. Those files do not exist yet, so no real-photograph
number is claimed.

## Experiment log

| Run | Data | Parameters | Metric | Notes |
|---|---|---|---|---|
| `benchmark.py --cases 120 --seed 20261220` | synthetic, 120 cases, 300 items | 50 mm ArUco marker, 4 px/mm rectified, default colour profiles | unoccluded MAE 0.67 mm, MAPE 1.22%; occluded MAE 6.43 mm; recall 99.3% | reference detected in 120/120; scalar baseline reaches 10.36 mm MAE at 50° tilt |

## Failure cases observed

- Two same-coloured items touching so closely that the watershed keeps them as
  one region: reported as a single item with an inflated long side (1 of 300
  items in the benchmark).
- Partly occluded items: measured across the visible part only, biased low by
  roughly the hidden fraction (mean bias −5.5 mm in the benchmark).
- Items whose colour falls outside the selected profiles are not found at all;
  the item count is the signal to check the colour settings.

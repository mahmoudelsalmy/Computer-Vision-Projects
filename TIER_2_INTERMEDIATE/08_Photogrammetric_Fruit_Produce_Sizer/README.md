# 08. Photogrammetric Fruit & Produce Sizer

Measures the dimensions of produce in millimetres from a single photograph that
contains a printed reference marker of known size on the same flat surface.

The camera pose is not assumed: the marker gives a plane homography, the image is
rectified to a metric top-down view, and every length is read off that view. A
single millimetres-per-pixel scale, which is only correct when the camera is
perpendicular to the plane, is kept as a documented fallback and is used in the
benchmark as the baseline that the homography is compared against.

## Objective
Estimate produce dimensions from a calibrated image and reference object.

## Required pipeline

## Overview

Measures the size of fruit or produce lying on a surface, using a printed marker in the same
photograph as the scale reference, so the measurement is on the ground plane rather than in the
image plane.

## Problem statement

A camera at an angle turns a circle into an ellipse and compresses distance non-uniformly. A
size measured in pixels is therefore meaningless without the plane's homography, and the scale
reference has to be in the same plane as the object.

## Objectives

- Recover the ground-plane homography from a printed marker.
- Measure item size in millimetres rather than pixels.
- Report error against known sizes on a benchmark with exact truth.
- Be explicit that every reported number is synthetic.

## Algorithms

Marker detection and corner ordering, a four-point homography to the plane, and size
measurement of the segmented item outline in plane coordinates. The marker's known size supplies
the metric scale.

## System architecture

`src/` holds marker detection, plane geometry, segmentation and the CLI. `scripts/` holds the
synthetic renderer and the benchmark; `data/input/sample.jpg` with `sample_truth.json` is the
committed sample the documented command runs on.
Camera/plane calibration → segmentation → reference scale → real-world size estimate.

## How it works

1. **Calibration.** An ArUco marker (`DICT_4X4_50`, id 0, 50 mm side by default)
   is detected and its four corners are refined to sub-pixel accuracy. The four
   corners of a known square define a homography from the marker's metric frame
   to the image. A plain black square is supported as an alternative marker
   (`--marker square`) when an ArUco marker cannot be printed, and four corners
   can be supplied by hand (`--marker manual`) when detection fails.
2. **Rectification.** The image is warped onto a top-down metric view of the
   plane at 4 px/mm, so one rectified pixel is 0.25 mm everywhere on the plane.
   This is the step that removes the effect of camera tilt: foreshortening along
   the tilt direction is undone by the same homography that sets the scale.
3. **Segmentation.** Produce is isolated by hue ranges on the rectified image
   (yellow, orange, red, green and purple by default). Morphological opening and
   closing use kernels measured in millimetres, items that touch are separated
   with a watershed on the distance transform, and contours are filtered by area
   and solidity. The reference marker is masked out and never measured.
4. **Measurement.** Each contour is reduced to a minimum-area rectangle on the
   metric plane, giving width, height, equivalent diameter and area in
   millimetres, plus the centroid in plane coordinates.

The estimated plane tilt, in degrees from perpendicular, is reported for every
image. It is derived from the ratio of the singular values of the local affine
part of the homography, which is exact under orthographic projection and a close
approximation at the fields of view and working distances of a phone camera. It
is a diagnostic only and does not enter the measurement.

### When the manual fallback is needed
Automatic detection fails when the marker is not fully inside the frame, is
heavily blurred or overexposed, is too oblique to decode, or is a different id or
dictionary from the one requested. In those cases pass the marker corners
directly:

```bash
# a synthetic sample ships with the project: four items at a known scale
python -m src.cli data/input/sample.jpg --marker scalar \
  --reference-width-mm 50 --reference-pixels 200 --out-dir data/output

# your own photo, with the marker corners given by hand
python -m src.cli photo.jpg --marker manual --marker-side-mm 50 \
  --reference-corners "412,318;655,326;648,571;405,563"
```

Corners are in printed order: top-left, top-right, bottom-right, bottom-left, in
pixels of the input image. `--marker scalar --reference-width-mm 50
--reference-pixels 300` reproduces the original approach for comparison, and is
only valid for a perpendicular view.

## Data
Fruit next to a ruler/reference card on a flat plane. `data/input/` is for your
own photographs and `data/output/` for generated results; neither is committed.
The capture protocol in `docs/real-data.md` states exactly how to photograph them
so that the result is measurable against caliper readings.

## Setup
Python 3.10+. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`opencv-contrib-python` is required for the ArUco module. The code uses
`cv2.aruco.ArucoDetector`, which needs OpenCV 4.7 or newer.

## Run

```bash
python -m src.cli photo.jpg --out-dir data/output
```

```
marker=aruco mm_per_px=0.3171 tilt=23.9deg items=3
 #   width_mm  height_mm  equiv_dia_mm   area_mm2         centre_mm
-------------------------------------------------------------------
 0      78.31      68.41         73.08     4194.1    (202.7, 126.2)
 1      75.48      67.88         71.49     4014.5     (116.6, 85.3)
 2      47.73      33.59         39.95     1253.4     (56.7, 137.9)
```

That output is from one benchmark case at 24° of tilt, whose true sizes are
77.99 x 67.41, 74.96 x 67.35 and 47.76 x 33.24 mm.

Useful options:

| Option | Meaning |
|---|---|
| `--marker {aruco,square,manual,scalar}` | reference type |
| `--marker-side-mm` | true side length of the printed marker |
| `--colors yellow,orange,red,green,purple,brown` | colour profiles to include |
| `--min-area-mm2` | smallest accepted item area |
| `--px-per-mm` | density of the rectified working image |
| `--max-output-px` | longest side of the rectified image |
| `--json` | machine-readable output |

Outputs in `--out-dir`: `rectified.png` (metric top-down view), `mask.png`
(segmentation), `annotated.png` (input with the detected marker and measured
boxes) and `measurements.json`.

Exit codes: `0` measured, `2` unreadable input, `3` reference marker not found,
`4` no produce found, `5` invalid arguments.

## Results

Measured on the synthetic benchmark in `scripts/benchmark.py`. Every case is a
rendered plane with a printed 50 mm ArUco marker and one to four produce items of
known true size, seen under a randomised camera tilt, in-plane rotation, layout,
colour, illumination gradient, colour cast, sensor noise and blur, with about
45% of cases hiding part of one item behind a neutral object.

Reproduce with:

```bash
python scripts/benchmark.py --cases 120 --seed 20261220 --out docs/results --save-samples
```

Seed `20261220`, 120 cases, 300 ground-truth items, 47 s on a laptop CPU.
Artifacts: `docs/results/benchmark_cases.csv` (one row per item),
`docs/results/benchmark_summary.json` (all aggregates),
`docs/results/error_vs_tilt.png`, and three example cases as
`docs/results/case_*_{input,annotated,rectified}.png`.

**Reference detection.** 120/120 cases (100%). Mean corner localisation error
0.41 px, maximum 0.51 px. Mean tilt estimate error 3.0°.

**Item recall.** 298 of 300 ground-truth items matched (99.3%), with 7 false
positives, all fragments of items hidden by an occluder.

**Size accuracy.**

| Subset | Items | MAE (mm) | Median abs. error (mm) | 95th pct (mm) | MAPE | Bias (mm) |
|---|---|---|---|---|---|---|
| Unoccluded | 237 | 0.67 | 0.44 | 1.30 | 1.22% | +0.53 |
| Partly occluded | 61 | 6.43 | 4.81 | 17.89 | 11.94% | −5.51 |
| All matched | 298 | 1.84 | 0.55 | 10.30 | 3.41% | −0.70 |

**Effect of camera tilt.** Unoccluded items, error against the true angle between
the camera axis and the plane normal:

| Tilt | Items | MAE (mm) | MAPE |
|---|---|---|---|
| 0° | 38 | 0.42 | 0.83% |
| 10° | 35 | 1.48 | 2.19% |
| 20° | 33 | 0.58 | 1.05% |
| 30° | 36 | 0.55 | 1.05% |
| 40° | 41 | 0.50 | 1.07% |
| 50° | 54 | 0.57 | 1.18% |

The plane homography keeps the error flat out to 50° of tilt. The same cases
measured with a single millimetres-per-pixel scale degrade as expected:

| Tilt | MAE, homography (mm) | MAE, scalar scale (mm) | MAPE, scalar scale |
|---|---|---|---|
| 0° | 1.53 | 1.53 | 3.08% |
| 10° | 2.53 | 3.94 | 7.48% |
| 20° | 1.83 | 6.85 | 11.76% |
| 30° | 2.06 | 8.29 | 15.35% |
| 40° | 1.70 | 8.70 | 15.66% |
| 50° | 1.58 | 10.36 | 20.69% |

Both columns include occluded items, which is why the homography column is
around 1.5-2.5 mm rather than 0.5 mm; the comparison between the two columns is
what matters, and it is on identical images.

### What is synthetic and what is real
Every number in the size tables above comes from synthetic images. No figure in
this README is a real-world measurement: there is no photographed produce and no
physically measured reference behind any number here. The scenes model a pinhole
camera, a planar surface, printed markers and flat-shaded produce with a colour
gradient and noise. They do not model lens distortion, real fruit shape, waxy
specular highlights, motion blur or a real cloth background.

A real-data evaluation was searched for and could not be built from published
data; the next section states what was found, what was rejected and why, and the
ten-minute capture protocol that closes the gap with the owner's own
photographs.

### Limitations
- A single planar scale is only valid when the produce lies on the reference
  plane. An item resting on top of another, or a curved surface whose highest
  point is well above the plane, is measured with a bias proportional to its
  height above the plane divided by the camera distance.
- Partly hidden items are measured across the visible part only and are
  under-reported by roughly the hidden fraction; see the occluded row above.
  The pipeline does not currently detect or flag occlusion.
- Two items of the same colour that touch can merge into one contour and be
  reported as one item. This happened once in 300 items; the watershed split
  does not separate every configuration.
- Colour segmentation assumes the background differs in hue from the produce and
  that lighting is reasonably diffuse. Strong colour casts, coloured containers
  or deep shadows on a similarly coloured surface break it.
- Accuracy depends on the marker occupying a reasonable share of the frame and
  being sharply focused; the reported corner error, not the scene size, is the
  quantity to watch.
- Lens distortion is not modelled or corrected. At the fields of view and
  distances used here its effect is small, but it grows towards the frame edges
  on wide-angle phone lenses.
- The tilt estimate is an approximation (see above) and is not used for
  measurement.
- No real-photograph number exists yet. Published datasets with a printed
  reference and per-item measured sizes were searched for and none was both
  licensed for this use and downloadable; `docs/real-data.md` records the search,
  the rejections and the ten-minute capture protocol that replaces them.

### Real photographs: no licensed dataset, and the capture protocol

A dataset that would give this project a real-data number has to hold real
photographs of produce on a plane, a reference of known physical size in the same
frame, per-item measured sizes for this project's own metric, a licence readable
at the source, and a download that works. Six candidates were examined on
21 December 2026 and each one failed on at least one of those points:

| Dataset | Why it cannot be used here |
| --- | --- |
| PFuji-Size (Dataverse, CC BY 4.0) | diameters belong to per-apple 3D point clouds from structure-from-motion; no planar photograph and no printed marker |
| PApple_RGB-D-Size and AmodalAppleSize_RGB-D | scale comes from a depth sensor, not a printed marker; both Zenodo records answered HTTP 403 to this network |
| PMDS-YOLO citrus (ScienceDB, CC BY 4.0) | caliper diameters for 100 fruits and a 25 mm coin, but the coin is a circle so only the scalar fallback applies, the ground truth covers 100 of 1,287 images with no file mapping, and the download is behind an account login |
| ECUSTFD (CC BY 4.0) | a 25 mm coin in every frame, but the ground truth is volume and weight, not linear size; the item rests on a plate, not on the reference plane |
| Strawberry Database (Dryad, CC0 1.0) | 89.98 GB of pictures and 3D scans, no printed reference in the photographs |
| RPC, Fruits-360, MinneApple, DeepFruits | class labels or boxes only, no physical size ground truth |

No unlicensed substitute was used and no real-photograph number is claimed.
`docs/real-data.md` records the search, the licence as stated at each source, the
download attempt and the full rejection reasons.

The gap closes with ten photographs taken by the owner: print the default 50 mm
ArUco marker at 100 % scale, put it flat on a matte surface whose colour differs
from the produce, measure eight to ten items with a caliper (longest dimension and
the perpendicular one), photograph one item per frame with the whole marker
inside the frame, record the sizes in `data/input/capture/measurements.csv`, and
run

```bash
python scripts/evaluate_capture.py --captures data/input/capture
```

The script writes `docs/results/real_capture.json` and
`docs/results/real_capture.md` with per-item errors, mean and median absolute
error, MAPE and bias. Neither file exists yet: until the captures are taken, this
project has no real-data number, and the README says so. `docs/real-data.md`
carries the protocol step by step, including what breaks calibration and what the
resulting numbers will and will not show.

### Real-image check (one image, qualitative)

One real photograph was used as a sanity check on the scale path, not as a
performance measurement. The image is a photograph of two passionfruit on a grey
card with a stainless steel rule and a colour reference chart, by Ross Berteig
(Monrovia, California, USA), from Wikimedia Commons
(`Passionfruit with ruler and color reference.jpg`), licensed CC BY 2.0. It is
copied unmodified to `docs/results/real_case_passionfruit_input.jpg`. The
credits and licence section below carries the author, the licence link and the
change made in the annotated copy.

The rule is graduated in sixteenths of an inch on its upper edge; the tick
spacing measured 208 px per inch, giving a scale of 0.1221 mm per pixel. That is
a scalar reference on a flat-lay photograph, so the run used
`--marker scalar --reference-width-mm 25.4 --reference-pixels 208` on the upper
part of the frame, with the colour chart cropped out because its saturated
patches are indistinguishable from produce by hue.

Result: the pipeline returned a single item of 76.6 x 55.7 mm at 8 px/mm. That is
the bounding box of both fruit together, not either fruit, because the two items
sit close enough for the closing step to bridge the gap between them and for the
watershed to keep them as one region. Read against the same rule, each fruit is
roughly 57 x 32 mm, so the scale path is consistent with the rule to within a few
millimetres, while segmentation fails on this particular image. No accuracy
figure is claimed from this image; it is one failure case, and it is the same
failure mode listed in the limitations above. The annotated output is
`docs/results/real_case_passionfruit_annotated.png`.

### Image credits and licences

This project's code is MIT licensed (repository `LICENSE`). The two photograph
files under `docs/results/` are third-party material and keep their own licence:

| File | What it is | Credit and licence |
|---|---|---|
| `real_case_passionfruit_input.jpg` | Unmodified copy of the Commons original (same bytes, SHA-1 `27384dfc9b25a8db0c6a5431573d8d04fbe7a603`) | "Passionfruit with ruler and color reference" by Ross Berteig, from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Passionfruit_with_ruler_and_color_reference.jpg), licensed [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Originally posted to Flickr at <https://www.flickr.com/photos/51035786238@N01/23334404>. |
| `real_case_passionfruit_annotated.png` | Derivative work: the same photograph, scaled and with this project's measurement overlay drawn on it by `src/measurement.py` | Same work by Ross Berteig, **changes made** (rescaled to 960 x 690 and annotated), distributed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). |

CC BY 2.0 asks for credit to the author, a link to the licence, and an indication
of changes. Both files carry that in this table; the annotated file is the one
with changes. The rule and the colour chart are part of the photograph, not
separate assets.

## Tests

```bash
python -m pytest -q
```

56 tests covering scale recovery from a known marker, sub-pixel corner accuracy,
plane/image round trips, square-marker and manual calibration, tilt estimation,
metric rectification, measurement of rectangles and ellipses of known size,
rotated items, multiple items, touching items, small-speck rejection, missing
marker, empty and unreadable input, invalid arguments, and the end-to-end CLI
including its exit codes. Eight further tests cover the capture evaluation: CSV
validation, a rendered scene scored against its known true size, a missing marker,
an unreadable file, and the error aggregates. Every test builds its own images; no
test needs a file from the repository or a photograph.

## Layout
- `src/calibration.py`: marker detection, plane homography, rectification, tilt.
- `src/segmentation.py`: colour profiles, morphology, watershed split, filtering.
- `src/measurement.py`: metric measurements and annotation drawing.
- `src/pipeline.py`: end-to-end analysis.
- `src/cli.py`: command line interface; `src/main.py` is a compatibility shim.
- `scripts/synthetic_scene.py`: the synthetic scene renderer.
- `scripts/benchmark.py`: the benchmark and its aggregates.
- `scripts/evaluate_capture.py`: scores the pipeline against caliper measurements
  in the owner's own photographs.
- `tests/`: pytest suite.
- `docs/methodology.md`: method notes and the experiment log.
- `docs/real-data.md`: the dataset search, the rejections and the capture protocol.
- `docs/results/`: benchmark artifacts and example outputs.
- `data/input/`, `data/output/`: local data, not committed.

## Stretch goal
Colour-based ripeness/grade classification. Not implemented.

## Responsible use and limitations
Use consented or appropriately licensed data. The measurements are a
photogrammetric estimate on a plane, not a certified metrology result; do not use
them for trade, billing or regulatory grading.

## Future improvements

- No licensed real photograph dataset with a printed scale reference was found; that is the
  single biggest gap and it needs a data source, not code.
- Non-planar items (a pile of fruit) break the plane assumption.
- Marker detection at oblique angles is the fragile step.

## References

- Search notes for real datasets: `docs/real-data.md`
- Dataset sources and licence position: `docs/dataset_sources.md`
- Synthetic benchmark records: `docs/results/`

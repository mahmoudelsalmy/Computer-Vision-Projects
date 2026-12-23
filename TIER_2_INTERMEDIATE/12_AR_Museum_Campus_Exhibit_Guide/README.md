# 12. AR Museum & Campus Exhibit Guide

Exhibit information anchored to printed ArUco markers. A marker is detected in
the frame, its pose is recovered with `solvePnP`, and an information panel is
projected through that pose, so the panel stays attached to the marker as the
camera moves, turns or backs away.

![Input frame with three markers](docs/results/01_input_frame.png)

![Anchored overlay](docs/results/02_anchored_overlay.png)

The panel above each marker is drawn by projecting a panel texture through the
estimated pose. Nothing in the overlay is positioned in screen coordinates: the
four panel corners are 3D points in the marker frame, and the panel translates,
rotates and scales because those points move with the marker. The frame above
shows three markers with distinct content at 0.85 m, 1.00 m and 1.10 m, each
at a different orientation.

![Pose response](docs/results/03_pose_response.png)

The same marker seen from four viewpoints: frontal at 1.2 m, 40 degrees off
axis at 0.9 m, -35 degrees at 1.6 m, and 2.4 m with a 12 degree in-plane roll.
The panel follows each one.

## Pipeline

## Overview

An augmented-reality guide for a museum or campus: printed markers give the camera pose, and
an overlay is anchored to the plane those markers define.

## Problem statement

Marker-based AR fails in two ways: the pose is noisy when the marker is small or oblique, and
the overlay drifts when the plane is misestimated. Both have to be measured against known
geometry rather than judged from a video.

## Objectives

- Detect AprilTag markers and estimate the camera pose from them.
- Anchor an overlay to the plane the markers define.
- Check calibration against a camera with known intrinsics.
- Report how the detector behaves on real photographs.

## Algorithms

AprilTag detection in the 36h11 family, corner refinement, PnP pose estimation and a plane
homography for the overlay. Calibration is checked by recovering the intrinsics of a rendered
camera and comparing them with the truth.

## System architecture

`src/` holds detection, calibration, pose and rendering; `scripts/` renders the calibration
views and runs the benchmarks; `data/real_images/` holds five real photographs with their
provenance in `NOTICE.md`.

| Stage | Module | What it does |
|---|---|---|
| Calibration | `src/ar_exhibit/calibration.py` | Estimates intrinsics and distortion from chessboard views, validates and stores them as JSON. |
| Detection | `src/ar_exhibit/markers.py` | Detects markers from a configurable ArUco dictionary with sub-pixel corner refinement. |
| Pose | `src/ar_exhibit/pose.py` | Solves the square planar pose with `SOLVEPNP_IPPE_SQUARE`, refines it with Levenberg-Marquardt, reports reprojection error and pose ambiguity. |
| Overlay | `src/ar_exhibit/overlay.py` | Projects a panel defined in marker coordinates and warps the content texture onto the projected quadrilateral. |

## Results

All numbers below come from a single run of the benchmark. Nothing here is
estimated or hand-entered: `docs/results/benchmark_results.json` holds every
case, and `docs/results/benchmark_tables.md` holds the full grid.

### How the benchmark works

`scripts/benchmark.py` renders a scene containing one marker card at a known
pose with a known camera, runs the real detector and the real pose estimator on
that frame, and compares the result against the pose that produced it.

* Camera: 1280x720, focal length 900 px, no lens distortion (ideal pinhole).
* Marker: `DICT_4X4_50`, 150 mm side, printed on a card with a white quiet zone.
* Imaging: Gaussian blur of 1.0 px and additive Gaussian noise of 3.0 grey levels, applied after rendering.
* Grid: 10 distances (0.4 to 5.0 m) x 6 viewing angles (0 to 70 degrees) x 3 marker ids = 180 cases.
* Per case: a fixed random roll within +/-8 degrees, pitch within +/-6 degrees and a small lateral offset, all drawn from the recorded seed.

The scene is rendered rather than photographed. Ground truth is therefore exact
by construction: the pose that generated each frame is the pose the error is
measured against. This isolates detection and pose estimation from the errors a
real capture chain would add.

### Detection and pose accuracy

180 cases, 171 detected (95.0%). Medians over the detected markers:

| Metric | Median | Maximum |
|---|---|---|
| Rotation error | 0.199 deg | 122.81 deg |
| Reprojection error | 0.032 px | 0.590 px |
| Translation error | 3.6 mm | - |

Pooled over all viewing angles:

| distance | marker size | detection rate | rotation error | reprojection error |
|---|---|---|---|---|
| 0.4 m | 307 px | 1.00 | 0.04 deg | 0.03 px |
| 0.6 m | 204 px | 1.00 | 0.07 deg | 0.04 px |
| 0.8 m | 152 px | 1.00 | 0.09 deg | 0.03 px |
| 1.0 m | 120 px | 1.00 | 0.12 deg | 0.02 px |
| 1.5 m | 80 px | 1.00 | 0.18 deg | 0.02 px |
| 2.0 m | 60 px | 1.00 | 0.20 deg | 0.04 px |
| 2.5 m | 48 px | 1.00 | 0.31 deg | 0.03 px |
| 3.0 m | 39 px | 1.00 | 0.49 deg | 0.04 px |
| 4.0 m | 30 px | 0.83 | 2.30 deg | 0.12 px |
| 5.0 m | 24 px | 0.67 | 11.73 deg | 0.25 px |

By viewing angle at 1.0 m:

| viewing angle | marker size | detection rate | rotation error | reprojection error |
|---|---|---|---|---|
| 0 deg | 135 px | 1.00 | 0.30 deg | 0.01 px |
| 15 deg | 132 px | 1.00 | 0.18 deg | 0.03 px |
| 30 deg | 126 px | 1.00 | 0.09 deg | 0.02 px |
| 45 deg | 114 px | 1.00 | 0.09 deg | 0.02 px |
| 60 deg | 104 px | 1.00 | 0.11 deg | 0.03 px |
| 70 deg | 92 px | 1.00 | 0.14 deg | 0.03 px |

### Where it degrades

Detection is unaffected by distance up to 3.0 m at every viewing angle tested,
and up to 5.0 m at 45 degrees or less. Beyond that the marker is smaller than
about 30 px on its long side and the detector starts to lose it:

* At 60 degrees off axis, detection stays at 100% to 3.0 m, falls to 67% at
  4.0 m and to 0% at 5.0 m, where the marker is 20 px wide.
* At 70 degrees off axis, detection stays at 100% to 3.0 m, falls to 33% at
  4.0 m and to 0% at 5.0 m, where the marker is 19 px wide.
* At 0 to 45 degrees, detection held at 100% out to the largest distance tested,
  5.0 m, where the marker is 27 px wide. Within that span the range is limited
  by the frame and the printed marker size, not by the detector.

Pose accuracy degrades before detection does, and the failures are of two
different kinds:

* Up to 2.5 m the median rotation error is at most 1.01 degrees in every cell
  of the grid.
* At 3.0 m it reaches 2.75 degrees for a frontal marker while staying below
  0.6 degrees at 30 to 70 degrees off axis.
* At 4.0 m the pooled median is 2.30 degrees, and 6 of the 171 poses are wrong
  by more than 10 degrees, with a worst case of 122.8 degrees. These are pose
  flips: a square planar target has a second pose solution, and at small marker
  sizes corner noise is enough to select it.
* At 5.0 m the median rotation error is 11.73 degrees pooled, and 15.35 degrees
  at 15 degrees off axis.

A frontal marker is the worst-conditioned case for rotation, not the best. At
3.0 m a frontal marker is 45 px and an oblique one at 45 degrees is 38 px, yet
the frontal pose is several times less accurate. With no perspective skew, the
out-of-plane rotation of a small square is only weakly observable, so the same
corner noise produces a larger angular error. Oblique views supply the skew
that pins the rotation down.

The reprojection error does not reveal any of these failures. Every one of the
171 poses reprojects to within 0.59 px, including the pose that is 122.8
degrees wrong. For a planar target the reprojection error measures how well a
pose fits the four corners, and a flipped pose fits them equally well. The
`ambiguous` flag on `MarkerPose`, raised when a second IPPE solution comes
within 1 px of the best one, is the usable signal instead: it is set for 69 of
the 171 estimates, and for every estimate beyond 3.0 m.

Practical reading for a 150 mm marker in a 1280x720 frame: pose is reliable to
about 2.5 m, corresponding to a marker of roughly 48 px, and detection is
reliable to 4 m or beyond depending on the viewing angle. Below about 40 px the
reprojection error will not warn you that the pose has become unreliable, so a
deployment should check marker size or the ambiguity flag rather than the
reprojection error.

### Calibration accuracy

`data/calibration/sample_calibration.json` was produced from 15 synthetic
chessboard views rendered with a camera whose intrinsics are known exactly, so
the routine can be checked against the truth:

| Parameter | True value | Recovered | Error |
|---|---|---|---|
| fx | 920.00 px | 919.60 px | -0.04% |
| fy | 920.00 px | 920.20 px | +0.02% |
| principal point | (640.00, 360.00) px | (639.03, 359.40) px | 1.14 px |
| RMS reprojection error | - | 0.046 px | - |

![Calibration views](docs/results/04_calibration_views.png)

All 15 views contained a detectable 9x6 chessboard. This measures how well the
calibration routine recovers a known camera from clean views; it is not a
substitute for calibrating a physical camera, where lens distortion, print
flatness and corner-detection noise all matter more.

### Real photographs: a check, not a benchmark

The benchmark above is rendered. `data/real_images` holds five real photographs
published with OpenCV's ArUco module (Apache 2.0, provenance and SHA-256 in
[`data/real_images/NOTICE.md`](data/real_images/NOTICE.md)), and
`scripts/check_real_images.py` runs the project's detector on them:

```bash
python scripts/check_real_images.py
python src/main.py detect data/real_images
```

| Image | Dictionary | Markers detected | Marker side (px) | Control: `DICT_4X4_50` |
|---|---|---|---|---|
| `choriginal.jpg` | `DICT_6X6_250` | 17 | 20 to 31 | 0 |
| `chocclusion_original.jpg` | `DICT_6X6_250` | 13 | 20 to 30 | 0 |
| `singlemarkersoriginal.jpg` | `DICT_6X6_250` | 6 | 30 to 44 | 1 (id 17) |
| `diamondmarkers.jpg` | `DICT_4X4_50` | 0 | - | 0 |
| `gboriginal.jpg` | `DICT_4X4_50` | 0 | - | 0 |

36 markers across five photographs, and three of the files return at least one.
Full detail in [`docs/results/real_image_check.md`](docs/results/real_image_check.md).

**Five photographs are not a benchmark.** There is no known pose for any of
them, no detection rate to compute and no way to measure accuracy from them.
What they do establish is that the detector works on photographs of printed
markers and not only on renders, and what a mismatched dictionary claims to
see: on `singlemarkersoriginal.jpg` the project's default dictionary reports one
marker that is not in the picture. That false positive is the practical reason
the dictionary has to match the printed markers rather than be guessed.

The two zero rows are honest misses, not detector failures to hide:

* `diamondmarkers.jpg` holds ChArUco diamond boards. Each diamond is four
  markers around a black square, so neighbouring markers have no white quiet
  zone between them and the square-marker detector cannot see them. Diamonds
  need the diamond detector, which this project does not use.
* `gboriginal.jpg` is a printed sheet photographed at an angle. No predefined
  OpenCV dictionary identifies any of its markers at the project's parameters.
  Loosening the detector until it returned something produced two candidates
  that both claimed marker id 0, the signature of a false positive, so the row
  stays at zero rather than being tuned up.

### Capturing your own benchmark frames

The gap between five photographs and a benchmark closes with your own camera,
and that route has no licensing question at all: AprilTag images are BSD-2, and
the photographs would be yours.

1. **Print AprilTag markers.** The 36h11 family is at
   [`AprilRobotics/apriltag-imgs`](https://github.com/AprilRobotics/apriltag-imgs)
   (BSD-2). Print at 100% with no fit-to-page scaling, mount the print flat on
   card, and measure the black border's side length with a ruler afterwards.
   That measured size, not the nominal one, is what `--marker-length` takes.
2. **Calibrate the camera you will shoot with**, using the chessboard path that
   already exists:
   `python src/main.py calibrate data/calibration/views --cols 9 --rows 6 --square-size <measured m>`.
   A phone and a laptop have different intrinsics, so the calibration file has to
   come from the same camera.
3. **Lock the camera.** Fixed focus, fixed exposure, fixed white balance, no
   digital zoom, no HDR, no portrait-mode blur, full resolution, PNG or
   high-quality JPEG.
4. **Shoot a grid.** Distances of 0.5, 1, 1.5, 2, 3 and 4 m; angles of 0, 30, 45
   and 60 degrees off axis; five frames per cell, varying the roll slightly
   between frames. Keep the whole marker inside the frame and nothing between
   the camera and the print.
5. **Name the files so they can be grouped:**
   `<dictionary>_<size>mm_<distance>m_<angle>deg_<n>.png`, for example
   `apriltag36h11_150mm_1.5m_30deg_03.png`.
6. **Run it:**
   `python scripts/check_real_images.py --images data/real_frames --dictionary DICT_APRILTAG_36h11`
   writes a detection rate per distance and angle, and
   `python src/main.py detect data/real_frames --dictionary DICT_APRILTAG_36h11`
   prints the per-frame table.

What that measures: a real detection rate on real photographs, which is a
measurement. What it still does not measure: pose accuracy. For that you need
ground truth, either a fixed rig with the marker's position measured in three
dimensions, or a printed board whose geometry is known, scored by the
reprojection error over all of its corners. Without one of those, report the
detection rate and the spread of the pose across repeated frames of a static
scene, and say that is what was measured. The synthetic benchmark above remains
the only place in this project where pose error is measured against a known
pose.

### Reproducing the results

```bash
# Camera calibration: render the views, then calibrate from them.
python scripts/make_calibration_views.py
python scripts/calibrate.py

# Benchmark (seed 20261220, 180 cases, about 15 s).
python scripts/benchmark.py --seed 20261220 --marker-length 0.15

# Plots and example frames.
python scripts/plot_results.py
python scripts/make_examples.py
```

Seed: **20261220**. Recorded with OpenCV 5.1.0, Python 3.10.

![Detection rate](docs/results/05_benchmark_detection_rate.png)

![Rotation error](docs/results/06_benchmark_rotation_error.png)

## Limitations

* **The evaluation is synthetic.** Every frame in the benchmark and in
  `docs/results` is rendered by `src/ar_exhibit/synthetic.py` from a known pose
  with an ideal pinhole camera. No real printed marker was captured, and no
  physical camera was calibrated. The renderer models perspective projection,
  sensor noise and optical blur, but not lens distortion, rolling shutter,
  specular highlights, motion blur, JPEG compression or print defects. Real
  capture will be less forgiving than these numbers, especially at the
  detection limit.
* **Pose ambiguity is not resolved.** A square planar target has two poses that
  reproject almost identically. The marker's asymmetric bit pattern resolves it
  at close range, but the benchmark shows it failing beyond about 3 m. The code
  reports the ambiguity rather than guessing; it does not use temporal
  filtering or a second marker to disambiguate.
* **The real-image check is five photographs.** `data/real_images` establishes
  that the detector works on photographs and that a wrong dictionary produces a
  false positive; it cannot establish a detection rate or an accuracy, because
  none of those frames has a known pose. The protocol above is the route to a
  real benchmark, and until it has been run the synthetic numbers are the only
  quantitative ones.
* **Marker size is fixed at 150 mm** in all measurements. Accuracy scales with
  the marker's pixel size, so a larger printed marker extends the working
  range roughly in proportion.
* **The overlay is a flat panel in the marker plane.** It does not occlude
  correctly against scene geometry, and overlapping panels are drawn
  far-to-near rather than depth-tested.
* **Single frame at a time.** There is no tracking between frames, so the
  overlay can jitter with per-frame corner noise.

## Setup

Python 3.10+. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

ArUco lives in the contrib package, so `opencv-contrib-python` is required
rather than plain `opencv-python`. On a machine without a display,
`opencv-contrib-python-headless` is a drop-in replacement.

## Usage

All commands run from this directory.

```bash
# Calibrate from a directory of chessboard images.
python src/main.py calibrate data/calibration/views \
    --cols 9 --rows 6 --square-size 0.025 \
    --output data/calibration/sample_calibration.json

# Report the markers in one frame.
python src/main.py detect data/input/frame.png --json

# The same on a whole directory of frames, which is the route for your own captures.
python src/main.py detect data/real_images
python src/main.py detect data/real_images --json

# Marker poses in metres and degrees.
python src/main.py pose data/input/frame.png \
    --calibration data/calibration/sample_calibration.json --marker-length 0.15

# Anchored overlay, for an image or a video.
python src/main.py overlay data/input/frame.png \
    --calibration data/calibration/sample_calibration.json \
    --marker-length 0.15 \
    --content data/content/exhibits.json \
    --output data/output/overlay.png
```

`--marker-length` is the printed side length in metres, measured across the
black border, and it sets the scale of the recovered pose: a wrong value gives
a proportionally wrong distance. `--content` maps marker ids to exhibit text;
`data/content/exhibits.json` is an example, and without it a built-in set of
three exhibits is used.

## Layout

```
src/main.py                  command line entry point
src/ar_exhibit/markers.py    dictionary, detection, marker geometry
src/ar_exhibit/calibration.py intrinsics from chessboard views
src/ar_exhibit/pose.py       solvePnP pose per marker
src/ar_exhibit/overlay.py    anchored panel projection and rendering
src/ar_exhibit/synthetic.py  deterministic scene renderer for tests and benchmark
src/ar_exhibit/realcheck.py  directory of photographs -> per-image detections
scripts/check_real_images.py the real-image check and capture grid summary
src/ar_exhibit/cli.py        argument parsing and command handlers
scripts/                     calibration, benchmark, plots, example frames
tests/                       pytest suite, no external files or camera needed
data/calibration/            committed sample calibration and its procedure
data/content/exhibits.json   example marker-id to content mapping
data/real_images/            five published photographs (Apache 2.0) and their NOTICE
docs/results/                measured results, plots and example frames
```

## Tests

```bash
python -m pytest
```

108 tests, about 6 seconds, no network, no camera, and no files beyond the five
photographs committed in `data/real_images`. They cover marker rendering and
detection round trips, pose recovery for known synthetic poses, calibration on
synthetic chessboard views, calibration validation failures, overlay projection
geometry, frames with no markers, unreadable input, the command line paths, and
the real-image check: the detection counts quoted above, the false positive a
mismatched dictionary produces, the capture-name scheme and the directory
route.

## Responsible use and limitations

Use consented or appropriately licensed content for exhibits. Markers and
overlays are not a safety or navigation aid: pose accuracy degrades sharply
with distance and viewing angle, and a wrong pose is not always visible from
the reprojection error.

## Future improvements

- Five real photographs is a small sample; 3 of 5 carry detectable markers, which says more
  about print quality and lighting than about the detector.
- Rolling-shutter and motion blur are not modelled.
- Larger marker families and multi-marker boards would improve pose stability.

## References

- AprilTag images, BSD-2: https://github.com/AprilRobotics/apriltag-imgs
- Provenance of the real photographs: `data/real_images/NOTICE.md`
- Dataset position: `docs/dataset_sources.md`

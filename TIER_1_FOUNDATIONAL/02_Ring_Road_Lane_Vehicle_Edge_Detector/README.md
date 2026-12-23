# 02. Ring-Road Lane & Vehicle-Edge Detector

This project implements three classical stages on road footage, without any deep
model:

- **lane-marking detection**: grayscale, Gaussian blur, Canny edges, a
  trapezoidal region of interest, a probabilistic Hough transform, slope-based
  left/right grouping and a least-squares line fit;
- **vehicle-edge detection**: oriented Sobel edge maps, tall vertical edge runs
  as candidate vehicle sides, geometric pairing on the road plane, and a
  three-term box score;
- **a learned baseline for comparison**: HOG features with a linear SVM, trained
  on labelled KITTI frames, evaluated on the same held-out frames as the
  handcrafted vehicle stage so the two are directly comparable.

It does not classify vehicles, track them over time, estimate their range or warn
about lane departure. Both vehicle detectors are measured on synthetic scenes with
exact ground truth and on real KITTI footage; the real-footage numbers are much
worse than the synthetic ones and are reported as they are.

## Scope

## Overview

The project reads a road scene and reports two things a driving-assistance demo needs: where
the lane boundaries are, and where other vehicles are. Both come from classical edge geometry,
with a HOG + linear SVM baseline on the same frames for comparison.

## Problem statement

Lane markings and vehicle edges are thin, low-contrast features that break under occlusion and
dashed paint. A pipeline that only works on clean synthetic frames is not evidence of anything,
so every stage is measured twice: once on synthetic scenes with exact ground truth and once on
real KITTI footage, where the numbers are much worse and are reported as they are.

## Objectives

- Detect lane boundaries and vehicle edges with classical geometry, no learned detector required.
- Measure on synthetic ground truth and on real footage separately, never mixing the two.
- Choose the operating point on frames the evaluation does not use.
- Ship a small sample so the documented command runs without a KITTI account.

## Algorithms

Lane extraction uses gradient orientation filtering, thresholding and a Hough transform with
angular constraints. Vehicle edges use a vertical-edge response followed by morphological
grouping. The baseline is HOG features with a linear SVM, trained on KITTI training frames that
are disjoint from the evaluation frames. The vehicle-score threshold is selected on a dev seed
and reported on a disjoint test seed, so the published operating point is checked rather than
assumed.

## System architecture

`src/` holds lane detection, vehicle detection and the CLI. `scripts/` holds the synthetic
benchmarks, the KITTI evaluation and the threshold protocol. The synthetic renderer that
produces the committed sample clip is the same one the benchmark uses, so the sample exercises
the real code path.

The output is two lane-boundary estimates and zero or more vehicle boxes, per
frame. Not implemented: vehicle classification, tracking, distance estimation,
lane-departure warnings, curved-lane models, and anything that would justify a
road-safety claim.

## Pipeline

Lane stage:

1. Convert the frame to grayscale and blur it with a 5x5 Gaussian kernel.
2. Run Canny edge detection with thresholds 50/150.
3. Keep only the edges inside a trapezoidal ROI that covers the road surface ahead of the camera.
4. Detect line segments with `cv2.HoughLinesP` (threshold 45, minimum length 35 px, maximum gap 100 px).
5. Split the segments into a left and a right group by the sign of their slope.
6. Fit one straight line per group with `cv2.fitLine` and draw it from the bottom of the frame up to 60% of the frame height.

Vehicle-edge stage:

1. Compute Sobel gradients and split them by orientation into a vertical-edge map
   (the sides of a vehicle) and a horizontal-edge map (its roof line and bumper).
2. Threshold the vertical map and close it along its own direction, then take the
   longest vertical run of each connected component. A run at least 12 px tall,
   clear of the bottom of the frame, is a candidate side edge.
3. Pair side edges that are 16-220 px apart, stand on the same ground row,
   overlap vertically, and are each about as long as a box of that apparent width
   should be tall (a vehicle is 1.5 m tall and 1.8 m wide, so its apparent height
   is 0.83 of its apparent width).
4. On the road plane the ground-contact row follows from the apparent width
   alone, so the box bottom is taken from the geometry and the observed edge end
   is kept only as a check.
5. Score each candidate on side support, top/bottom support and contrast with the
   surrounding road; drop the ones below 0.45 and thin the rest by non-maximum
   suppression, including containment.

Pixel parameters are defined for a 640-pixel-wide frame and scaled with the frame
width, so the 1242x375 KITTI frames are handled with the same physical
assumptions.

Learned baseline (HOG + linear SVM):

1. A HOG descriptor over a 64x48 window (8x8 cells, 2x2 blocks, 8 px block
   stride, 9 orientation bins): 1260 values per window, computed on the crop
   resized to the window.
2. A linear SVM trained on those features (OpenCV's SMO solver, C = 0.01), with
   the weight vector read back exactly and normalised so a decision value is a
   distance from the hyperplane in margin units.
3. A sliding window over nine scales from 1.0 to 3.05, scored for every window
   position in one matrix multiply per scale, then greedy non-maximum
   suppression at 0.4 IoU.
4. The decision threshold (0.5) is chosen on the dev frames by F1 and then fixed;
   the model is trained on 120 KITTI training frames that are disjoint from the
   dev and evaluation frames, with one round of hard-negative mining.

## Layout

```
src/preprocessing.py       grayscale, blur, Canny, ROI mask, input validation
src/lane_fitting.py        Hough segments, slope classification, line fit, overlay drawing
src/vehicle_edges.py       oriented edge maps, side edges, candidate boxes, scoring, NMS
src/hog_vehicle.py         HOG features, linear SVM, sliding window, NMS (learned baseline)
src/main.py                detection entry points and command-line interface
scripts/benchmark.py       synthetic ground-truth benchmark for the lane stage
scripts/benchmark_vehicles.py  synthetic ground-truth benchmark for the vehicle stage
scripts/evaluate_kitti_road.py real-footage evaluation on KITTI
tests/                     pytest suite (synthetic frames, no video files required)
docs/results/              benchmark reports and output examples
docs/results/kitti/        KITTI frame lists, derived overlays and the real-footage report
docs/dataset.md            data sources, licences and what is not committed
data/input/                place input videos (and the local KITTI download) here
data/output/               generated videos (not committed)
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# a synthetic clip ships with the project: 60 frames of a lane scene, 640x360
python src/main.py data/input/clip.mp4
```

The annotated video is written to `data/output/lanes.mp4`. Both stages are drawn:
green lane boundaries, red vehicle boxes with their scores. Use `--output` to
change the destination, `--max-frames` to stop early, and `--lanes-only` to draw
lane boundaries only, which is what the earlier lane-marking detector did:

```bash
python src/main.py data/input/clip.mp4 --output data/output/clip_annotated.mp4 --max-frames 120
python src/main.py data/input/clip.mp4 --lanes-only
```

`src/main.py` exits with status 1 and a message on stderr when the input cannot
be opened.

## Test

```bash
pytest -q
```

108 tests, no video file needed. The lane suite covers ROI masking,
plausible-slope filtering (including near-horizontal, near-vertical and noisy
false positives), `fitLine` behaviour when only one side is present, frames with
no lines, invalid and empty frame input, the command-line path, and end-to-end
detection on a synthetic scene. The vehicle suite covers the road ROI, the
orientation split of Sobel edges, thresholding and closing, longest-run
extraction, side-edge selection (short runs and runs reaching the bottom of the
frame are rejected), candidate geometry including the road-plane check, IoU and
containment, suppression, the three scoring terms, detection on rendered scenes
with and without vehicles, drawing, the entry point, and the `--lanes-only` flag.
The baseline suite covers the descriptor size, feature extraction, crop clipping,
SVM sign and determinism on separable data, non-maximum suppression, thresholding
and the window cap, the sliding window, and drawing.

## Evaluation

### What is measured and how

Three kinds of measurement, all with ground truth that does not come from the
detector:

- **Synthetic lane benchmark** (`scripts/benchmark.py`): scenes rendered from an
  analytic road model, so the true boundary parameters are exact.
- **Synthetic vehicle benchmark** (`scripts/benchmark_vehicles.py`): the same road
  renderer plus vehicles drawn as boxes of known size at known positions, so each
  vehicle's true image box is exact.
- **Real-footage evaluation** (`scripts/evaluate_kitti_road.py`): KITTI object
  frames with their published 2D vehicle boxes, and KITTI Road frames with their
  published ego-lane masks. The same script trains the HOG + linear SVM baseline
  on a separate list of KITTI training frames and evaluates it on the same
  held-out frames. See `docs/dataset.md` for the source, the licence and exactly
  what is and is not committed.

The frame lists are disjoint by construction: 120 training frames, 30 dev frames
(used only to choose operating points: the road-plane tolerance and the SVM
threshold), 70 evaluation frames and 20 vehicle-free frames.

Synthetic lane benchmark, in detail. Each frame is rendered from a pinhole camera
model with a known height and focal length over a flat road plane. A lane boundary
is a straight line at lateral offset `X0` and heading `psi` relative to the camera
axis, so its projection is also a straight line:

```
u(v) = cx + f * tan(psi) + (X0 / H) * (v - cy)
```

The true slope of that line is `X0 / H` and its value at the horizon row is
`cx + f * tan(psi)`. Both can be recovered from the detector's fitted line, which
gives two directly comparable errors per boundary:

- **lateral offset error** in metres at the camera plane, from the fitted slope;
- **heading angle error** in degrees, from the fitted line evaluated at the horizon row.

Scene parameters: 640x360 frames, focal length 350 px, camera height 1.4 m, lane
half width 1.75 m, marking width 0.15 m, markings rendered from 2.5 m to 25 m
ahead. Randomised per frame: lateral offset of the lane centre (±0.25 m), heading
(±2°), exposure (0.65-1.25x scale plus an offset), sensor noise (sigma 1.5-8),
road texture, dashed instead of solid markings (50% of frames by default), and an
opaque patch covering part of one boundary at a configurable rate.

A fit counts as **within tolerance** when both boundaries are fitted and both are
within 0.25 m lateral offset error and 2° heading error. Detection success
(both boundaries fitted) and fit validity (both within tolerance) are reported
separately, because a line is fitted in every frame of these runs even when the
fitted line is wrong.

Synthetic vehicle benchmark, in detail. Vehicles are 1.8 m wide, 1.5 m tall and
4.2 m long boxes standing on the road plane at 8-30 m, with a dark or light body,
a bumper, a rear window, a number plate and a contact shadow. The camera sits at
1.4 m, below the 1.5 m roof, so the silhouette of a box is exactly its rear face
and the ground-truth box is that projected rectangle. A detection counts as
correct when it matches a ground-truth box at IoU >= 0.5, one ground truth and one
prediction per match, greedy in score order. Five runs of 200 frames each, same
seed as the lane benchmark:

- **mixed**: 0-3 vehicles, 8-30 m ahead, the headline precision/recall run;
- **empty**: lane scenes with no vehicle at all, where every box is a false positive;
- **near**: one vehicle, 8-14 m ahead;
- **two**: exactly two vehicles at different ranges, which stresses pairing;
- **clutter**: no vehicles, but the opaque patch the lane benchmark uses.

Real-footage protocol. Vehicles: KITTI `Car`, `Van` and `Truck` boxes whose
truncation is at most 0.3 and whose width and height are at least 30 px (a 30 px
car is about 40 m ahead at KITTI's focal length), predictions whose centre falls
inside a `DontCare` region ignored, matching at IoU 0.5. The 70 frames all contain
at least one such vehicle, so that run measures precision and recall; a second
list of 20 frames with no vehicle label at all measures the false-positive rate.
Lanes: for every row between 0.62 and 0.95 of the frame height, the leftmost and
rightmost ego-lane pixel of the published mask give the reference x for the fitted
left and right lines.

### Results

#### A. Synthetic lane benchmark

Measured on 2026-12-20, 100 frames per run, fixed seed 20261220. Runtime is the
mean wall-clock time of one `detect_lanes` call per frame, single process,
single thread, OpenCV 5.1.0, and excludes scene rendering.

| Run | Occlusion rate | Both boundaries fitted | Within tolerance | Lateral offset MAE | Lateral offset median | Lateral offset p95 | Heading MAE | Heading median | Heading p95 | Mean runtime |
|---|---|---|---|---|---|---|---|---|---|---|
| A: mixed conditions | 0.25 | 100% | 99% | 0.036 m | 0.020 m | 0.053 m | 0.424° | 0.228° | 0.524° | 0.99 ms |
| B: no occlusion | 0.00 | 100% | 99% | 0.045 m | 0.019 m | 0.058 m | 0.522° | 0.203° | 0.584° | 0.97 ms |
| C: heavy occlusion | 0.60 | 100% | 95% | 0.043 m | 0.019 m | 0.062 m | 0.578° | 0.218° | 0.733° | 0.89 ms |

Per-side detail for run A (100 detections on each side):

| Side | Lateral offset MAE | Lateral offset median | Lateral offset bias | Heading MAE | Heading median | Heading bias |
|---|---|---|---|---|---|---|
| Left | 0.022 m | 0.017 m | -0.015 m | 0.259° | 0.252° | +0.221° |
| Right | 0.050 m | 0.021 m | +0.046 m | 0.589° | 0.199° | -0.561° |

#### B. Synthetic vehicle benchmark

Measured on 2026-12-21, 200 frames per run, fixed seed 20261220, 640x360 frames,
score threshold 0.45, OpenCV 5.1.0, NumPy 2.2.6. Runtime is the mean wall-clock
time of one `detect_vehicle_edges` call per frame and excludes scene rendering.

| Run | Vehicles | Predictions | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Mean runtime |
|---|---|---|---|---|---|---|---|---|---|---|
| A: mixed, 0-3 vehicles, 8-30 m | 313 | 243 | 165 | 78 | 148 | 0.68 | 0.53 | 0.59 | 0.93 | 5.7 ms |
| B: empty road | 0 | 0 | - | - | - | - | - | - | - | 6.4 ms |
| C: one vehicle, 8-14 m | 200 | 168 | 121 | 47 | 79 | 0.72 | 0.60 | 0.66 | 0.96 | 6.5 ms |
| D: two vehicles, 10-25 m | 400 | 349 | 205 | 144 | 195 | 0.59 | 0.51 | 0.55 | 0.94 | 6.2 ms |
| E: clutter, no vehicles | 0 | 0 | - | - | - | - | - | - | - | 5.8 ms |

Recall in run A by range: 8-14 m 50/88 (57%), 14-20 m 37/82 (45%), 20-26 m 44/89
(49%), 26-30 m 34/54 (63%). On the 165 matched boxes the centre is off by 0.79 px
on average and the width by -0.32%, so a box that is found is found accurately;
the errors that matter are the misses and the 78 false positives (0.39 per frame
in run A, 0.72 per frame in run D). Runs B and E produced no boxes at all: on
these scenes the score threshold leaves nothing behind when there is no vehicle.

#### C. Real footage (KITTI)

Vehicles, 70 KITTI object frames at 1242x375, 27.2 ms per frame:

| Metric | Value |
|---|---|
| Vehicles in the frames | 310 |
| Qualifying vehicles (truncation <= 0.3, at least 30x30 px) | 210 |
| Predictions | 43 |
| True positives / false positives / false negatives | 16 / 27 / 194 |
| Precision | 0.37 |
| Recall | 0.076 |
| Recall over the 170 qualifying rear-facing vehicles | 0.094 |
| Recall over all 310 vehicles | 0.052 |

The rear-facing subset is defined using KITTI `rotation_y`: the absolute yaw
angle is within 25° of 90° (not within 25° of zero). This selects vehicles
whose rear face is presented to the camera, matching the detector's assumed
1.8 m-wide rear silhouette. The evaluation report records both the 90° centre
and the 25° tolerance explicitly.
| Mean IoU of the 16 matches | 0.73 |
| False positives per frame | 0.39 |
| False positives per frame on 20 vehicle-free frames | 0.95 |

Lanes, 24 KITTI Road frames that carry an ego-lane mask, 6.7 ms per frame:

| Metric | Value |
|---|---|
| Both boundaries fitted | 22 of 24 (92%) |
| Median absolute error | 32 px |
| Mean absolute error | 67 px |
| 95th percentile absolute error | 229 px |
| Signed bias | +3.2 px |
| Rows within 10 px | 31% of 5446 rows |
| Runtime | 6.7 ms per frame |

These real numbers are the honest state of the pipeline. The lane half tracks the
ego lane well on the frame shown in `docs/results/kitti/` but the median error of
32 px on a 1242-wide frame is not a lane-accurate result, and the vehicle half
finds fewer than one vehicle in ten. Neither half is validated for real-world use
and nothing here should be read as a real-world performance claim.

#### C2. Learned baseline on the same real frames

A handcrafted detector that finds 8% of vehicles says little on its own: the
question is whether the geometry is the problem or the task is simply hard at this
size. The HOG + linear SVM baseline answers it on exactly the same frames, the
same ground-truth rule and the same IoU 0.5 matching, with its decision threshold
(0.5) chosen on the 30 dev frames by F1 and then fixed.

| Detector | Training data | Predictions | TP | FP | FN | Precision | Recall | F1 | Mean IoU | FP/frame | FP/frame, vehicle-free frames | Runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Handcrafted edge pairing | none, fixed constants | 43 | 16 | 27 | 194 | 0.37 | 0.076 | 0.13 | 0.73 | 0.39 | 0.95 | 27 ms |
| HOG + linear SVM | 120 KITTI frames, 4905 crops | 142 | 50 | 92 | 160 | 0.35 | 0.238 | 0.28 | 0.67 | 1.31 | 1.30 | 122 ms |

The learned baseline finds 3.1 times as many of the 210 qualifying vehicles at the
same precision (0.35 against 0.37), so what the geometric approach costs is
recall: 0.076 against 0.238. What it buys is speed and restraint: 27 ms against
122 ms per frame, and a third of the false positives per frame (0.39 against
1.31). Both are far from usable on a road; the honest reading is that the
handcrafted stage is a cheap geometric prior that misses most real vehicles, and
that even a standard learned baseline at this data scale reaches only 24% recall.
The baseline's own failures are the ordinary ones: it fires on road furniture and
on the back of trucks, and it misses the small, distant and heavily occluded cars
that make up most of the remaining 160 misses.

The two figures `kitti_hog_hit.jpg` and `kitti_hog_miss.jpg` show the baseline's
detections (yellow) against the published boxes (blue) on two evaluation frames:
two of six qualifying vehicles found with two false positives in the first, one of
four with seven false positives in the second.

#### D. Lane accuracy: what was tried

The 32 px median lane error invited two cheap fixes, both measured on the same 24
frames and both rejected:

- scaling the Hough pixel lengths with the frame width, as the vehicle stage does,
  made it worse (median 32.0 to 36.1 px, 22 to 21 frames with both boundaries);
- comparing only the near field (rows 0.75-0.95 of the height) made it worse still
  (median 66 px), so the error is not a far-field or curvature artefact: the fitted
  slope is already wrong at the bottom of the frame.

The lane stage is therefore left exactly as it was, and the limitation is recorded
rather than papered over: a single straight line per side cannot follow a curved
ego lane, which is what the 95th percentile of 229 px is made of.

### Reproduce

```bash
python scripts/benchmark.py --frames 100 --seed 20261220 --occlusion-rate 0.25 --dash-rate 0.5 --examples 4 --report-path docs/results/benchmark_report.json
python scripts/benchmark_vehicles.py --frames 200 --seed 20261220 --examples 4 --report-path docs/results/vehicle_benchmark_report.json
```

Run B and run C of the lane benchmark use the same command with
`--occlusion-rate 0.0` and `--occlusion-rate 0.6`. The full per-run report,
including the camera parameters and library versions, is written to
`docs/results/benchmark_report.json` and `docs/results/vehicle_benchmark_report.json`.

The real-footage evaluator selects the handcrafted vehicle score threshold
on the dedicated 30-frame dev list by F1, then freezes it before evaluating the
separate held-out frame list and vehicle-free frames. Pass `--vehicle-threshold`
only to override a fixed operating point; otherwise dev-only selection is automatic.

The real-footage numbers come from a local KITTI download (see
`docs/dataset.md`); the frame lists are committed so the numbers can be re-derived
without redistributing the images:

```bash
python scripts/evaluate_kitti_road.py --part all \
    --images-dir data/input/kitti/object/training/image_2 \
    --labels-dir data/input/kitti/object/training/label_2 \
    --road-dir data/input/kitti/road/training \
    --examples 3
```

`--part all` runs the handcrafted stage, the baseline (which retrains its SVM from
`docs/results/kitti/hog_train_frames.txt`, about 25 s) and the lane comparison, and
writes everything to `docs/results/kitti_road_report.json`. No trained model is
committed; it is rebuilt from the frame list each run.

The road-plane tolerance used on real frames (10%) and the baseline's SVM
threshold (0.5) were chosen on a separate set of 30 KITTI frames, listed in
`docs/results/kitti/vehicle_dev_frames.txt`; the handcrafted score threshold was
left at its synthetic default rather than tuned on real frames.

### Where the operating point comes from

`scripts/benchmark_vehicles.py` reports every run at `vehicle_edges.SCORE_THRESHOLD`,
and that constant was chosen on the same synthetic frames the benchmark reports, so
the published operating point was selected on its own evaluation set. That is the
one place in this project where the protocol was weaker than the rest.

`scripts/tune_vehicle_threshold.py` separates the two. It sweeps the threshold on
frames drawn from a dev seed, fixes the best F1 there, and reports the fixed
threshold on frames drawn from a different seed that the sweep never saw. Measured
with 100 frames per run:

| threshold | dev precision | dev recall | dev F1 |
| --- | --- | --- | --- |
| 0.25 | 0.5355 | 0.5282 | 0.5318 |
| 0.35 | 0.5508 | 0.5260 | 0.5381 |
| 0.45 | 0.6068 | 0.4808 | 0.5365 |
| 0.55 | 0.7016 | 0.3928 | 0.5036 |
| 0.65 | 0.6496 | 0.1716 | 0.2714 |

Dev selection picks 0.35, by 0.0016 F1 over 0.45 - inside the noise of a 100-frame
sweep. On the disjoint test seed the default 0.45 is better: precision 0.6366,
recall 0.5310, F1 0.5790, against 0.5651 / 0.5664 / 0.5657 at 0.35.

So the default operating point survives an honest held-out check and is left where
it is; what changed is that this is now measured rather than assumed. The report is
written to `docs/results/vehicle_threshold_protocol.json`.

### Output examples

`docs/results/` contains one input/overlay pair per lane scene category from lane
run A, saved at 640x360:

- `frame_007_*.jpg`: solid markings;
- `frame_001_*.jpg`: dashed markings;
- `frame_000_*.jpg`: part of the left boundary covered by an opaque patch, both boundaries still fitted;
- `failure_frame_008_*.jpg`: the frame outside tolerance.

and one input/overlay pair for each vehicle run that contains vehicles, with the
ground-truth box in blue and the detected boxes in red with their scores:

- `vehicles_mixed_hit_008_*.jpg`: three vehicles at different ranges, all found;
- `vehicles_near_hit_000_*.jpg`: one vehicle at about 12 m, found;
- `vehicles_two_hit_005_*.jpg`: two vehicles at different ranges, both found;
- `vehicles_mixed_miss_001_*.jpg`: a frame where at least one vehicle was missed.

`docs/results/kitti/` holds eight derived figures from the real-footage run:
three KITTI object frames with the ground-truth boxes in blue and the handcrafted
detections in red (the car ahead found next to a guardrail false positive; the car
ahead found among three false positives on garage doors and windows; a frame where
a qualifying vehicle was missed), two with the baseline's detections in yellow
(`kitti_hog_hit.jpg`, `kitti_hog_miss.jpg`), and three KITTI Road frames with the
fitted lane boundaries drawn over the published ego-lane mask. They are derived
figures redistributed under KITTI's CC BY-NC-SA 3.0 licence; see
`docs/dataset.md`.

## Failure modes

The observed lane failures are not misses: a line is returned in every frame of
these runs. They are fits that locked onto the wrong edge.

- **Occluder edges are treated as lane segments.** Classification looks only at
  the sign of a segment's slope, so a near-horizontal edge inside the ROI (the top
  of a shadow patch, the rear of a vehicle, a road seam) lands in the right-hand
  group. `failure_frame_008_*.jpg` shows this: the right-hand fit follows the top
  edge of the dark patch while the actual right marking stays unfitted. Raising the
  occlusion rate from 0.00 to 0.60 lowers the within-tolerance rate from 99% to 95%.
- **Texture that crosses a marking creates a short, strong edge with the wrong
  orientation.** A dark tar seam or shadow line running across a white marking
  produces a steep edge along its side. These segments are short, but `fitLine` is
  fed both endpoints of every segment with no weighting by length or by agreement
  with the rest of the group, so a few of them can dominate a small group. This is
  the cause of the single out-of-tolerance frame in lane run B, where occlusion is off.
- **The right side is less accurate than the left.** The trapezoid ROI ends at
  0.57 of the frame width at its top edge. When the lane centre moves right, the far
  end of the right marking leaves the ROI, so the right fit rests on fewer and
  nearer points. Lane run A shows 0.050 m against 0.022 m lateral MAE, and 0.589° against
  0.259° heading MAE.

The vehicle stage fails in three different ways:

- **A vehicle whose body matches the asphalt has no usable side edge.** The side
  edge has to rise out of the asphalt texture, and the score also needs the box
  interior to differ from the road around it. A dark body drawn close to the road
  tone, standing in its own shadow, is lost in the texture; those vehicles are the
  bulk of the 148 misses in run A.
- **One side edge is enough to lose the box.** Pairing needs both sides; a vehicle
  whose far side is occluded, cut by the frame edge or merged into a shadow
  produces one edge and no box. This is why run D, with two vehicles at different
  ranges, is the weakest synthetic run (recall 0.51) and why recall in run A does
  not simply fall with distance.
- **Architectural and roadside clutter looks like a vehicle.** On real KITTI
  frames the false positives are window and door frames on building facades, road
  signs and guardrail posts: tall vertical edges at a plausible separation whose
  bottom happens to sit near the predicted contact row. The frame in
  `docs/results/kitti/` shows three of them around one correctly detected car.

## Limitations

- Evaluation is mostly synthetic. The synthetic scenes are rendered from a
  flat-road pinhole model with no lens distortion, no camera pitch or roll, no
  rain, no glare, no night-time exposure and no oncoming headlights. Real dashcam
  footage is harder than every synthetic number above, and the real-footage
  numbers show how much harder.
- The real-footage sample is small: 70 object frames and 20 vehicle-free frames
  from one city sequence, and 24 road frames. It is a transfer check, not a
  benchmark result. The baseline is trained on 120 frames from the same sequence,
  so it shares that limitation.
- The learned baseline is a standard HOG + linear SVM at a small data scale (2748
  augmented positives from 120 frames). Its 24% recall at 35% precision is a
  property of that scale as much as of the method; a deeper model or ten times the
  data would change the comparison, and neither is in scope here.
- Only straight boundaries are modelled. Curves, lane merges, forks and worn or
  absent markings are outside both benchmarks.
- The vehicle stage is not a detector in the usual sense: it finds box-shaped edge
  configurations on the road plane. It does not classify, track, or estimate range,
  and it has no notion of what a vehicle looks like beyond its outline.
- The occluder in the synthetic scenes is a flat dark patch. It does not model the
  edges a real vehicle presents, and it is the only occlusion type tested.
- Runtime is a single-machine measurement of a single-threaded pipeline; it does
  not include video decoding or encoding. It is 5-7 ms per 640x360 frame and about
  27 ms per 1242x375 KITTI frame, which is the same work at four times the pixels.
- The ROI, the Hough parameters and the vehicle pixel parameters are fixed
  constants. They assume a camera mounted near the centre of the lane, roughly
  level, at about 1.4 m height, and they will need re-tuning for another mounting
  position.

## Data and licensing

- **Synthetic scenes** are generated by the two benchmark scripts from a seeded
  random generator; nothing is downloaded and nothing is committed except the
  rendered example frames under `docs/results/`.
- **KITTI** (object detection and road benchmarks, `cvlibs.net/datasets/kitti`) is
  used for the real-footage measurement under **CC BY-NC-SA 3.0**: attribution,
  non-commercial use, and share-alike for derived work. The dataset itself is not
  committed. What is committed: the frame lists, the evaluation report, and eight
  derived overlay figures, which carry the same licence. `docs/dataset.md` records
  the exact source, licence and files.
- **Input footage** belongs in `data/input/`, which is excluded from the repository
  so that private dashcam footage with identifiable people, number plates and
  locations is never committed.

## Responsible use and limitations

This detector is an educational classical-vision pipeline, not a driver-assistance
or safety system, and it must not be used to control a vehicle. Dashcam footage can
contain identifiable people, number plates and locations, so do not commit private
footage to this repository.

## Future improvements

- Real-road recall is 0.076 on KITTI frames. That is the honest state: the synthetic operating
  point does not transfer, and fixing it needs either a learned detector or a KITTI-specific
  calibration.
- KITTI needs no account for the archives themselves, so further real-road work is a matter of
  downloading more frames, not of access. What limits this measurement is the detector, not the data.
- Temporal smoothing across frames, which a single-frame detector cannot provide.

## References

- KITTI Vision Benchmark Suite: https://www.cvlibs.net/datasets/kitti/
- Dataset details and licence: `docs/dataset_sources.md`
- Threshold protocol measurements: `docs/results/vehicle_threshold_protocol.json`

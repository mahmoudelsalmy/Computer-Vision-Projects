# 02. Ring-Road Lane-Markings Detector

This project implements classical lane-marking detection for road footage. It does not detect or classify vehicles; the historical folder name is retained for repository compatibility. The implemented pipeline is: grayscale, Gaussian blur,
Canny edges, a trapezoidal region of interest, a probabilistic Hough transform,
slope-based left/right grouping (rejecting near-horizontal and near-vertical segments) and a least-squares line fit.

## Scope

The output contains left/right lane-boundary estimates only. Vehicle detection, vehicle-edge extraction, object tracking and lane-departure warnings are not implemented.

## Pipeline

1. Convert the frame to grayscale and blur it with a 5x5 Gaussian kernel.
2. Run Canny edge detection with thresholds 50/150.
3. Keep only the edges inside a trapezoidal ROI that covers the road surface ahead of the camera.
4. Detect line segments with `cv2.HoughLinesP` (threshold 45, minimum length 35 px, maximum gap 100 px).
5. Split the segments into a left and a right group by the sign of their slope.
6. Fit one straight line per group with `cv2.fitLine` and draw it from the bottom of the frame up to 60% of the frame height.

## Layout

```
src/preprocessing.py   grayscale, blur, Canny, ROI mask, input validation
src/lane_fitting.py    Hough segments, slope classification, line fit, overlay drawing
src/main.py            detection entry point and command-line interface
scripts/benchmark.py   synthetic ground-truth benchmark
tests/                 pytest suite (synthetic frames, no video files required)
docs/results/          benchmark report and output examples
data/input/            place input videos here (not committed)
data/output/           generated videos (not committed)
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
python src/main.py data/input/clip.mp4
```

The annotated video is written to `data/output/lanes.mp4`. Use `--output` to
change the destination and `--max-frames` to stop early:

```bash
python src/main.py data/input/clip.mp4 --output data/output/clip_annotated.mp4 --max-frames 120
```

`src/main.py` exits with status 1 and a message on stderr when the input cannot
be opened.

## Test

```bash
pytest -q
```

The suite covers ROI masking, plausible-slope filtering (including near-horizontal, near-vertical and noisy false positives), `fitLine`
behaviour when only one side is present, frames with no lines, invalid and empty
frame input, the command-line path, and end-to-end detection on a synthetic
scene. No video file is needed.

## Evaluation

### What is measured and how

Evaluation uses a synthetic benchmark with analytically known ground truth
(`scripts/benchmark.py`). No dashcam footage has been used yet, so the numbers
below describe behaviour on rendered scenes, not on real roads.

Each frame is rendered from a pinhole camera model with a known height and focal
length over a flat road plane. A lane boundary is a straight line at lateral
offset `X0` and heading `psi` relative to the camera axis, so its projection is
also a straight line:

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

### Results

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

Mean and median errors are small, but the distributions have a heavy tail: run A's
worst frame reached 2.65 m lateral offset error and 36.8° heading error, which is
the single frame outside tolerance. Mean absolute error is therefore not a good
summary on its own; the median, the 95th percentile and the within-tolerance rate
describe the behaviour better.

### Reproduce

```bash
python scripts/benchmark.py --frames 100 --seed 20261220 --occlusion-rate 0.25 --dash-rate 0.5 --examples 4 --report-path docs/results/benchmark_report.json
```

Run B and run C use the same command with `--occlusion-rate 0.0` and
`--occlusion-rate 0.6`. The full per-run report, including the camera parameters
and library versions, is written to `docs/results/benchmark_report.json`.

### Output examples

`docs/results/` contains one input/overlay pair per scene category from run A,
saved at 640x360:

- `frame_007_*.jpg`: solid markings;
- `frame_001_*.jpg`: dashed markings;
- `frame_000_*.jpg`: part of the left boundary covered by an opaque patch, both boundaries still fitted;
- `failure_frame_008_*.jpg`: the frame outside tolerance.

## Failure modes

The observed failures are not misses: a line is returned in every frame of these
runs. They are fits that locked onto the wrong edge.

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
  the cause of the single out-of-tolerance frame in run B, where occlusion is off.
- **The right side is less accurate than the left.** The trapezoid ROI ends at
  0.57 of the frame width at its top edge. When the lane centre moves right, the far
  end of the right marking leaves the ROI, so the right fit rests on fewer and
  nearer points. Run A shows 0.050 m against 0.022 m lateral MAE, and 0.589° against
  0.259° heading MAE.

## Limitations

- Evaluation is entirely synthetic. The scenes are rendered from a flat-road
  pinhole model with no lens distortion, no camera pitch or roll, no rain, no
  glare, no night-time exposure and no oncoming headlights. Real dashcam footage
  will be harder than every number above.
- No real dashcam corpus has been used. The dataset plan below is not yet done.
- Only straight boundaries are modelled. Curves, lane merges, forks and worn or
  absent markings are outside the benchmark.
- The occluder is a flat dark patch. It does not model the edges a real vehicle
  presents, and it is the only occlusion type tested.
- Runtime is a single-machine measurement of a single-threaded pipeline on
  640x360 frames; it does not include video decoding or encoding.
- The ROI and the Hough parameters are fixed constants. They assume a camera
  mounted near the centre of the lane, roughly level, at about 1.4 m height, and
  they will need re-tuning for another mounting position.

## Dataset plan

To move beyond synthetic scenes, collect 30-50 clips or frame sequences with
variation in:

- day, dusk and night lighting, including low sun and headlight glare;
- solid, dashed, worn and partly occluded markings;
- straight and curved road sections, and lane merges;
- wet and dry surfaces, shadows from trees and buildings, and tar seams.

Record the source and licence of every clip. Ground truth would come from manual
annotation of the two lane boundaries, or from a public dataset with per-frame
lane labels; the metrics and tolerances used above can be reused directly.

## Responsible use and limitations

This detector is an educational classical-vision pipeline, not a driver-assistance
or safety system, and it must not be used to control a vehicle. Dashcam footage can
contain identifiable people, number plates and locations, so do not commit private
footage to this repository; `data/input/` and `data/output/` are excluded for that
reason.

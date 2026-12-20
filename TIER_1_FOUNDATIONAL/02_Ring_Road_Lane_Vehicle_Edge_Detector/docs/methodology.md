# Methodology — Ring-Road Lane & Vehicle-Edge Detector

## Input and assumptions

- Input is a BGR `uint8` video frame. Single-channel frames are accepted and
  treated as already grayscale; empty, non-`uint8` and non-2/3-dimensional arrays
  are rejected with `ValueError`.
- The camera is assumed to be mounted near the centre of the lane, roughly level,
  at about 1.4 m height. The trapezoidal ROI and the Hough parameters are constants
  chosen for that mounting position and are not estimated per sequence. The vehicle
  stage uses the same camera height, plus a vehicle width of 1.8 m and a vehicle
  height of 1.5 m.
- Lane markings are assumed to be bright, roughly straight in the region below the
  horizon, and visible on both sides of the vehicle. Vehicles are assumed to be
  boxes standing on the flat road plane, showing their rear face, with both sides
  visible.

## Structure

Preprocessing (`src/preprocessing.py`), lane fitting (`src/lane_fitting.py`),
vehicle edges (`src/vehicle_edges.py`) and the command-line path (`src/main.py`)
are kept separate so each geometric stage can be tested without a video. The lane
algorithm is the original baseline: grayscale, 5x5 Gaussian blur, Canny 50/150,
trapezoidal ROI, `HoughLinesP` with threshold 45, minimum length 35 px and maximum
gap 100 px, slope-sign grouping, `cv2.fitLine` per group, and a drawn overlay from
the bottom of the frame to 60% of the frame height. The restructure did not change
any of those parameters.

## Lane benchmark design

Manual annotation of dashcam footage is not available yet, so the evaluation uses
rendered scenes whose ground truth is exact rather than approximate. Two properties
make that possible:

1. The road is a flat plane and the camera is a pinhole, so a straight line on the
   road projects to a straight line in the image.
2. With camera height `H`, focal length `f`, principal point `(cx, cy)` and a
   boundary at lateral offset `X0` and heading `psi`, substituting `f / Z =
   (v - cy) / H` into `u = cx + f X / Z` gives
   `u(v) = cx + f tan(psi) + (X0 / H)(v - cy)`.

The ground-truth line therefore has slope `X0 / H` and value `cx + f tan(psi)` at
the horizon row. The detector returns a line as `(x_bottom, y_bottom, x_top, y_top)`;
recovering its slope and its value at the horizon row gives the two errors reported:
lateral offset in metres (`slope * H` against `X0`) and heading in degrees
(`atan((u_horizon - cx) / f)` against `psi`).

Rendering: sky above the horizon row, asphalt with Gaussian texture and random
longitudinal streaks below it, the two markings drawn as perspective quadrilaterals
between 2.5 m and 25 m ahead (solid or dashed), an optional opaque patch over part
of one boundary, then a global exposure change and Gaussian sensor noise. Every
random draw comes from one seeded generator, so a run is reproducible from its seed.

## Vehicle-edge design

The stage is built from four decisions, each of which is testable on its own:

1. **Orientation split.** A vehicle side is a vertical edge, so the gradient points
   horizontally. Sobel gradients are split into a vertical-edge map (within 25° of
   horizontal gradient) and a horizontal-edge map (the complement, which carries the
   roof line and the bumper). The maps are clipped at a Sobel magnitude of 255,
   which a 3x3 Sobel reaches at a grey-level step of about 64.
2. **Side edges.** The vertical map is thresholded at 24, closed with a 7x1 kernel
   along the edge direction, and reduced to connected components. Each component
   contributes its longest vertical run, if that run is at least 12 px tall and stops
   clear of the bottom 8 rows. The bottom-row rule is what separates a vehicle side
   from a tar seam or a lane edge: those run from the horizon into the bottom of the
   frame, a vehicle side stops at its contact row. The longest-run rule keeps a side
   usable when the component also swallowed a lane marking that crosses it.
3. **Pairing on the road plane.** Two side edges form a candidate when they are
   16-220 px apart, end on the same ground row (within 25% of the shorter edge),
   overlap vertically by at least 55%, and each is between 0.5 and 1.6 times the
   height a box of that apparent width should have. That last factor is the geometry
   of the vehicle itself: a 1.5 m tall, 1.8 m wide vehicle has an apparent height of
   0.83 of its apparent width at every range.
4. **Contact row from geometry.** With camera height `Hc` and vehicle width `W`, a
   box whose apparent width is `w` pixels meets the road `(Hc / W) * w` rows below
   the horizon, whatever the focal length and the range, because the two cancel. The
   box bottom is taken from that relation and the observed end of the side edges is
   kept only as a check, with a tolerance that is 25% of the width by default. The
   reason is visible in the data: a side edge often runs on into the contact shadow
   and biases the observed row downward.

Scoring combines three terms in `[0, 1]`: side support (the weaker of the mean
vertical-edge strength along the two sides, weight 0.50), horizontal support (the
mean of the top and bottom edge strength, weight 0.30) and interior contrast (the
absolute grey-level difference between the box interior and a 6 px ring of road
around it, weight 0.20). Candidates below 0.45 are dropped; the rest are thinned
greedily by score, suppressing a box that overlaps a stronger one by more than 0.4
IoU or that lies more than 70% inside it. The containment rule exists because a
rear window or a number plate forms a second, smaller box inside the body.

Pixel parameters are defined for a 640-pixel-wide frame and multiplied by
`width / 640`, so a 1242-pixel-wide KITTI frame is handled with the same physical
assumptions rather than a second set of constants.

## Learned baseline (HOG + linear SVM)

The handcrafted stage is judged against a standard learned detector on the same
frames. It is deliberately the classic pre-deep-learning pipeline, so the
comparison isolates "handcrafted geometry" against "learned appearance" and
nothing else.

- **Features.** A HOG descriptor over a 64x48 window: 8x8 cells, 2x2 blocks, 8 px
  block stride, 9 orientation bins, 1260 values. A crop is resized to the window,
  so a vehicle at any range maps to the same feature space.
- **Classifier.** A linear SVM (OpenCV's SMO solver, C = 0.01, linear kernel). The
  weight vector is recovered exactly by reading the raw decision value of every
  unit vector, then divided by its norm so a decision value is a distance from the
  hyperplane in margin units. That normalisation is what makes one threshold
  meaningful across models and training sets.
- **Proposals.** A sliding window over nine scales from 1.0 to 3.05, scored for
  every window position in a single matrix multiply per scale, then greedy NMS at
  0.4 IoU with at most the 2000 strongest windows suppressed per frame.
- **Training data.** 120 KITTI training frames that are disjoint from the dev and
  evaluation lists. Positives are `Car`/`Van`/`Truck` boxes with truncation at most
  0.4, cropped at three context margins (0, 8%, 16%) and each crop mirrored: 2748
  positives from 458 boxes. Negatives are 8 random crops per frame that overlap no
  vehicle by more than 0.2 IoU, plus one round of hard-negative mining: the 10
  strongest non-vehicle windows per training frame from the first model, retrained
  once. The final training set is 4905 crops.
- **Operating point.** The decision threshold is chosen on the 30 dev frames by
  F1 over a fixed grid (0 to 1.2 in margin units) and then fixed; the evaluation
  frames never influence it. The selected threshold is 0.5.
- **No checkpoint is committed.** The model is rebuilt from the frame list by
  `scripts/evaluate_kitti_road.py --part hog`, which takes about 25 s.

## Vehicle benchmark design

Vehicles are rendered as 1.8 x 1.5 x 4.2 m boxes on the same road plane as the lane
scenes. The camera sits at 1.4 m, below the 1.5 m roof, so the silhouette of a box is
exactly its rear face: the ground-truth box is the projection of that rectangle, with
width `f W / Z` and height `f Vh / Z`. A rear view is rendered with a bumper, a rear
window, a number plate and a contact shadow, which is what gives it horizontal edges.
Body tone is drawn either dark (25-75) or light (150-210) on asphalt of 55-90, so a
share of vehicles are low-contrast on purpose.

Runs, all 200 frames, seed 20261220: `mixed` (0-3 vehicles, 8-30 m), `empty` (no
vehicles), `near` (one vehicle, 8-14 m), `two` (exactly two, 10-25 m) and `clutter`
(no vehicles, but the lane benchmark's opaque patch, which is a strong
horizontal-edge distractor). Matching is greedy in score order at IoU 0.5, one
ground truth and one prediction per match. The reported metrics are precision,
recall, F1, mean IoU of the matches, centre error in pixels, width error in percent,
false positives per frame, and recall per range bin.

## Metrics

Lane stage:

- **Both boundaries fitted**: a line was produced for each side.
- **Within tolerance**: both boundaries fitted and within 0.25 m lateral offset and
  2° heading. Reported separately from detection, because a line is fitted in every
  frame of these runs even when it is the wrong line.
- **Lateral offset MAE / median / p95**: over every fitted boundary, in metres.
- **Heading MAE / median / p95**: over every fitted boundary, in degrees.
- **Bias**: mean signed error, to show systematic offset rather than spread.
- **Runtime**: mean and p95 wall-clock time per frame, excluding scene rendering.

Vehicle stage:

- **Precision / recall / F1** at IoU 0.5.
- **Mean and median IoU** of the matched boxes, which separates "found" from "found
  accurately".
- **Centre error and width error** of the matched boxes.
- **False positives per frame**, measured on the runs that contain no vehicle.
- **Recall by range bin**, because the apparent size of a vehicle falls with range.
- **Runtime** per frame.

Real footage:

- Vehicles: the same precision/recall/IoU protocol, on KITTI `Car`/`Van`/`Truck`
  boxes with truncation at most 0.3 and at least 30x30 px, `DontCare` regions
  ignored. Two secondary numbers: over every vehicle box whatever its size, and
  over the rear-facing subset (`|rotation_y|` within 25° of 90°, a convention
  checked against the box aspect ratios in the labels rather than assumed).
- Lanes: for each row between 0.62 and 0.95 of the frame height, the leftmost and
  rightmost ego-lane pixel of the published mask are the reference x for the fitted
  left and right lines. The reported errors are absolute, signed bias, and the share
  of rows within 10 px.

## Experiment log

Lane runs: 100 frames each, seed 20261220, 640x360, dash rate 0.5, OpenCV 5.1.0,
NumPy 2.2.6, measured 2026-12-20.

| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| A | synthetic, seed 20261220 | occlusion 0.25 | 99% within tolerance, 0.036 m lateral MAE, 0.424° heading MAE, 0.99 ms/frame | Mixed conditions; one gross failure on an occluded frame. |
| B | synthetic, seed 20261220 | occlusion 0.00 | 99% within tolerance, 0.045 m lateral MAE, 0.522° heading MAE, 0.97 ms/frame | No occluders; one failure caused by a texture streak crossing a marking. |
| C | synthetic, seed 20261220 | occlusion 0.60 | 95% within tolerance, 0.043 m lateral MAE, 0.578° heading MAE, 0.89 ms/frame | Occlusion rate drives the within-tolerance rate down. |

Vehicle runs: 200 frames each, seed 20261220, 640x360, score threshold 0.45,
measured 2026-12-21.

| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| A | synthetic, seed 20261220 | 0-3 vehicles, 8-30 m | P 0.68, R 0.53, F1 0.59, mean IoU 0.93, 5.7 ms/frame | Recall 45-63% across range bins; 78 false positives in 200 frames. |
| B | synthetic, seed 20261220 | no vehicles | 0 boxes in 200 frames, 6.4 ms/frame | The score threshold leaves nothing behind on empty road. |
| C | synthetic, seed 20261220 | one vehicle, 8-14 m | P 0.72, R 0.60, F1 0.66, mean IoU 0.96, 6.5 ms/frame | The easiest run; the misses are low-contrast bodies. |
| D | synthetic, seed 20261220 | two vehicles, 10-25 m | P 0.59, R 0.51, F1 0.55, mean IoU 0.94, 6.2 ms/frame | Weakest run: one vehicle's edge pair is often broken by the other. |
| E | synthetic, seed 20261220 | no vehicles, lane clutter | 0 boxes in 200 frames, 5.8 ms/frame | The opaque patch does not produce boxes. |
| F | KITTI object, 70 frames | road-plane tolerance 0.10 | P 0.37, R 0.076, mean IoU 0.73, 0.39 FP/frame, 27 ms/frame | 16 of 210 qualifying vehicles; 0.95 FP/frame on 20 vehicle-free frames. |
| G | KITTI Road, 24 frames | unchanged lane pipeline | 22/24 both boundaries, median 32 px, 31% of rows within 10 px | The mask boundary is the edge of the ego lane, so a small bias is expected. |
| H | KITTI object, 70 frames | HOG + linear SVM, threshold 0.5 | P 0.35, R 0.238, mean IoU 0.67, 1.31 FP/frame, 122 ms/frame | 50 of 210 vehicles: 3.1x the handcrafted recall at the same precision, 4.5x the runtime. |
| I | KITTI object, 20 vehicle-free frames | HOG + linear SVM, threshold 0.5 | 1.30 FP/frame | The handcrafted stage produces 0.95 on the same frames. |
| J | KITTI Road, 24 frames | Hough lengths scaled by width/640 | 21/24 both boundaries, median 36.1 px | Rejected: worse than G. |
| K | KITTI Road, 24 frames | comparison restricted to rows 0.75-0.95 | median 66 px | Rejected: the error is not a far-field artefact. |

Reproduce:

```bash
python scripts/benchmark.py --frames 100 --seed 20261220 --occlusion-rate 0.25 --dash-rate 0.5 --examples 4 --report-path docs/results/benchmark_report.json
python scripts/benchmark_vehicles.py --frames 200 --seed 20261220 --examples 4 --report-path docs/results/vehicle_benchmark_report.json
python scripts/evaluate_kitti_road.py --part both --examples 3
```

## Failure analysis

Lane stage — two causes were confirmed by inspecting the failing frames and the
segment groups they produced:

- A near-horizontal edge inside the ROI (top edge of an occluder) is classified as
  a right-lane segment, because classification uses only the sign of the slope. The
  resulting right fit can follow the occluder instead of the marking.
- An edge crossing a marking (tar seam, shadow line) contributes short steep
  segments to the wrong group. `fitLine` receives both endpoints of every segment
  with no length weighting, so a few short segments can dominate a small group.

Both are properties of the original algorithm and were left unchanged; the fixes
(orientation limits relative to the expected lane direction, length-weighted or
RANSAC fitting) would be algorithm changes rather than cleanup.

Vehicle stage — three causes, each visible in the saved examples:

- **Low contrast.** A body whose tone is close to the asphalt produces no side edge
  that survives the threshold and the texture. This dominates the synthetic misses:
  the 148 false negatives of run A are mostly dark vehicles drawn within a few grey
  levels of the road.
- **A broken pair.** One side edge is not enough. Occlusion, a frame edge, or a
  shadow that merges the side into the road leaves a single edge and no box, which
  is why the two-vehicle run is the weakest one.
- **Clutter on real frames.** Windows, garage doors, road signs and guardrail posts
  are tall vertical edges at a plausible separation, and on KITTI they account for
  most of the 27 false positives: the frame in `docs/results/kitti/` shows three of
  them around one correctly detected car. The road-plane check removes the ones that
  do not sit at the right height, but a facade edge at the right height survives it.

## Next steps

- Run the lane pipeline on a consented dashcam corpus with manual lane annotations
  and report the same metrics and tolerances.
- Replace the single straight line per side with a curve model, which the KITTI Road
  errors (median 32 px, 95th percentile 229 px) point at directly.
- For vehicles, the two changes the data asks for are a road mask (so that facade
  edges are never candidates) and a symmetry term inside the box (which is what
  distinguishes a vehicle from a window). Neither is implemented here.
- The baseline shows what the handcrafted stage gives up: 24% recall against 8%,
  at 4.5x the runtime and three times the false positives per frame. The next
  honest step for either is more labelled data, not more constants.
- Add temporal smoothing and a lane-departure warning, which requires the tracked
  offset over time rather than per-frame fits.

# Methodology — Ring-Road Lane & Vehicle-Edge Detector

## Input and assumptions

- Input is a BGR `uint8` video frame. Single-channel frames are accepted and
  treated as already grayscale; empty, non-`uint8` and non-2/3-dimensional arrays
  are rejected with `ValueError`.
- The camera is assumed to be mounted near the centre of the lane, roughly level,
  at about 1.4 m height. The trapezoidal ROI and the Hough parameters are constants
  chosen for that mounting position and are not estimated per sequence.
- Lane markings are assumed to be bright, roughly straight in the region below the
  horizon, and visible on both sides of the vehicle.

## Structure

Preprocessing (`src/preprocessing.py`), lane fitting (`src/lane_fitting.py`) and the
command-line path (`src/main.py`) are kept separate so the geometric part of the
pipeline can be tested without a video. The algorithm is the original baseline:
grayscale, 5x5 Gaussian blur, Canny 50/150, trapezoidal ROI, `HoughLinesP` with
threshold 45, minimum length 35 px and maximum gap 100 px, slope-sign grouping,
`cv2.fitLine` per group, and a drawn overlay from the bottom of the frame to 60% of
the frame height. The restructure did not change any of those parameters.

## Benchmark design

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

## Metrics

- **Both boundaries fitted**: a line was produced for each side.
- **Within tolerance**: both boundaries fitted and within 0.25 m lateral offset and
  2° heading. Reported separately from detection, because a line is fitted in every
  frame of these runs even when it is the wrong line.
- **Lateral offset MAE / median / p95**: over every fitted boundary, in metres.
- **Heading MAE / median / p95**: over every fitted boundary, in degrees.
- **Bias**: mean signed error, to show systematic offset rather than spread.
- **Runtime**: mean and p95 wall-clock time of `detect_lanes` per frame, excluding
  scene rendering.

## Experiment log

All runs: 100 frames, seed 20261220, 640x360, dash rate 0.5, OpenCV 5.1.0,
NumPy 2.2.6, measured 2026-12-20.

| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| A | synthetic, seed 20261220 | occlusion 0.25 | 99% within tolerance, 0.036 m lateral MAE, 0.424° heading MAE, 0.99 ms/frame | Mixed conditions; one gross failure on an occluded frame. |
| B | synthetic, seed 20261220 | occlusion 0.00 | 99% within tolerance, 0.045 m lateral MAE, 0.522° heading MAE, 0.97 ms/frame | No occluders; one failure caused by a texture streak crossing a marking. |
| C | synthetic, seed 20261220 | occlusion 0.60 | 95% within tolerance, 0.043 m lateral MAE, 0.578° heading MAE, 0.89 ms/frame | Occlusion rate drives the within-tolerance rate down. |

Reproduce:

```bash
python scripts/benchmark.py --frames 100 --seed 20261220 --occlusion-rate 0.25 --dash-rate 0.5 --examples 4 --report-path docs/results/benchmark_report.json
```

## Failure analysis

Two causes were confirmed by inspecting the failing frames and the segment groups
they produced:

- A near-horizontal edge inside the ROI (top edge of an occluder) is classified as
  a right-lane segment, because classification uses only the sign of the slope. The
  resulting right fit can follow the occluder instead of the marking.
- An edge crossing a marking (tar seam, shadow line) contributes short steep
  segments to the wrong group. `fitLine` receives both endpoints of every segment
  with no length weighting, so a few short segments can dominate a small group.

Both are properties of the original algorithm and were left unchanged; the fixes
(orientation limits relative to the expected lane direction, length-weighted or
RANSAC fitting) would be algorithm changes rather than cleanup.

## Next steps

- Run the pipeline on a consented dashcam corpus with manual lane annotations and
  report the same metrics and tolerances.
- Add temporal smoothing and a lane-departure warning, which requires the tracked
  offset over time rather than per-frame fits.

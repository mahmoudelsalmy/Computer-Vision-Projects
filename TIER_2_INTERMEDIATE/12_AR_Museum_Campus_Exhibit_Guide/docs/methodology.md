# Methodology — AR Museum & Campus Exhibit Guide

## Pipeline

1. **Calibrate the camera.** `src/ar_exhibit/calibration.py` finds the inner
   corners of a printed chessboard in a set of views and runs
   `cv2.calibrateCamera`, producing a 3x3 intrinsics matrix, five distortion
   coefficients and the RMS reprojection error over the views. Views where the
   board is not found are skipped and counted; at least six usable views are
   required, because a single view cannot separate focal length from distance.
2. **Detect markers.** `src/ar_exhibit/markers.py` thresholds the frame at
   several window sizes, extracts quadrilateral candidates, decodes them
   against the configured dictionary and refines each corner to sub-pixel
   accuracy. Corner accuracy matters directly: pose error grows roughly in
   proportion to corner error divided by marker size in pixels.
3. **Estimate pose.** `src/ar_exhibit/pose.py` assigns the marker's four
   corners their 3D positions in the marker frame and solves with
   `SOLVEPNP_IPPE_SQUARE`, the closed-form solution for a square planar target.
   Both IPPE solutions are scored by distortion-aware reprojection error, the
   best is refined with Levenberg-Marquardt, and the runner-up is kept so that
   ambiguity can be reported.
4. **Draw the anchored overlay.** `src/ar_exhibit/overlay.py` defines a panel as
   four 3D points in the marker frame, projects them through the estimated
   pose, and warps the content texture onto the resulting quadrilateral. The
   panel therefore moves, rotates and scales with the marker.

## Conventions

* Marker frame: `x` right, `y` up, `z` out of the card towards the viewer, with
  the origin at the marker centre. Corners are ordered top-left, top-right,
  bottom-right, bottom-left, matching the detector.
* Camera frame: OpenCV convention, `x` right, `y` down, `z` along the viewing
  direction. A marker facing the camera therefore has a rotation of
  `diag(1, -1, -1)`.
* `marker_length` is the printed side length across the black border, in
  metres. It sets the metric scale of the pose.

## Evaluation design

Ground truth comes from rendering, not from measurement. Each benchmark case
places a marker card at a known pose in front of a camera with known
intrinsics, projects the card through that camera and warps the marker bitmap
onto the projected quadrilateral. A planar card is an exact homography under a
pinhole projection, so the rendered frame is what a real camera would see up to
sampling, blur and noise, while the pose behind it is known exactly.

The renderer supersamples by two and averages down, pre-blurs textures that
would otherwise alias when small, and applies Gaussian blur and additive noise
in final-image pixels. Fixed seeds make every case reproducible.

Reported metrics per case:

| Metric | Definition |
|---|---|
| detected | the marker id was found in the frame |
| corner error | mean distance between detected and true corners, in px |
| reprojection error | mean distance between detected corners and corners reprojected from the estimated pose, in px |
| rotation error | geodesic angle between estimated and true rotation, in deg |
| translation error | distance between estimated and true position, in m |

## Experiment log

| Run | Data / version | Parameters | Result | Notes |
|---|---|---|---|---|
| Calibration | 15 synthetic chessboard views, seed 20261220 | 9x6 inner corners, 25 mm squares, 1280x720, f=920 px | fx 919.60 (-0.04%), fy 920.20 (+0.02%), principal point 1.14 px off, RMS 0.046 px | All 15 views usable. Synthetic views, so lens distortion and print flatness are absent. |
| Benchmark | 180 rendered cases, seed 20261220 | `DICT_4X4_50`, 150 mm marker, 10 distances x 6 angles x 3 ids, blur 1.0 px, noise 3.0 levels | 95.0% detected, median rotation 0.199 deg, median reprojection 0.032 px, median translation 3.6 mm | Detection drops at 4 m for 60-70 degrees; pose flips appear from 4 m. Full tables in `docs/results/`. |
| Tests | 91 pytest cases | - | 91 passed in 2.9 s | No external files or camera needed. |

## Failure cases observed

* **Pose flip at small marker size.** Six of 171 estimates were more than 10
  degrees wrong, worst 122.8 degrees, all at 4-5 m. The reprojection error of
  those poses stayed below 0.6 px, so the error is invisible in the fit
  residual.
* **Detection loss at oblique angles.** At 60-70 degrees off axis and 4-5 m the
  marker is 19-25 px wide, which is under 4 px per module, and detection drops
  to 0-67%.
* **Nested candidates on a large marker.** A large, cleanly printed marker
  produces several nested quadrilateral candidates at different threshold
  window sizes. At OpenCV's default `minMarkerDistanceRate` of 0.125 these are
  treated as one cluster and discarded, so the marker is missed; the detector
  in `markers.py` lowers it to 0.05, which keeps one detection.

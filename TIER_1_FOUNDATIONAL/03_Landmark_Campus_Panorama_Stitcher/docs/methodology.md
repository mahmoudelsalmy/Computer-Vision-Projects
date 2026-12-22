# Methodology — Landmark & Campus Panorama Stitcher

## 1. Input and acquisition conditions
Views of one scene, taken in left-to-right order, each overlapping its neighbour
by roughly 30-55%. The camera is assumed to rotate about its optical centre, so
the scene can be modelled as a plane and consecutive views are related by a
homography. Views must contain enough texture for ORB to find keypoints; a flat
or motion-blurred view produces no usable match.

## 2. Pipeline and parameters
| Stage | Method | Default |
|---|---|---|
| Features | SIFT, 3 octave layers, contrast threshold 0.025, edge threshold 10 | 4000 features per view |
| Matching | brute-force L2, k=2, Lowe ratio test in both directions | ratio 0.72, reciprocal matches only |
| Geometry | RANSAC homography, then least-squares refit on inliers | 4 px threshold, 8 inliers and 30% inlier ratio minimum |
| Chaining | pairwise transforms composed into the first view's frame | - |
| Canvas | bounding box of all projected view corners | - |
| Blending | distance-transform feathering, or Laplacian multi-band | feather, 4 bands |

Failure is explicit: fewer than 8 matches, fewer than 8 inliers, an inlier ratio
below 0.30, a degenerate or implausibly scaled homography, or a view with too
little texture all raise `StitchingError` with a message that names the cause.
Each pair also records normalized cross-correlation (NCC) over the warped overlap
and the projected source horizontal positions as diagnostics; NCC is not yet used
as an automatic rejection gate.

## 3. Evaluation protocol
Real photo series with known geometry are not available here, so the evaluation
is synthetic with exact ground truth:

1. Render a large, highly textured scene with a fixed seed.
2. Take N overlapping views by cropping that scene with a known rotation about a
   known centre, so each view's pixel-to-scene mapping is known analytically.
3. Run the real stitcher on the views exactly as a user would.
4. Compare with the ground truth:
   - **Reprojection error** - distance between each view's estimated and true
     position in the panorama, on a 25x25 grid per view.
   - **PSNR and SSIM** - panorama against the ground-truth scene inside the
     overlap region (ground-truth coverage >= 2 views, eroded by 2 px).
   - **Coverage completeness** - share of ground-truth panorama pixels the
     result fills.
   - **Success** - the pipeline returned a panorama; **within 5 px** - the mean
     view displacement is small enough not to be visible.
5. Record the seed, the command, the per-scene parameters and every metric.

Views also carry a small photometric gain (about +/-3%) and Gaussian noise, so
the benchmark is not a perfect-exposure special case.

## 4. Experiment log
| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| 1 | synthetic, seed 2026, 24 scenes | ORB 4000, ratio 0.75, RANSAC 4 px, feather | 24/24 stitched, 24/24 within 5 px, mean reproj 1.36 px, PSNR 27.00 +/- 5.80 dB, SSIM 0.898 +/- 0.088, coverage 96.4% | Original baseline. |
| 2 | synthetic, seed 2026, 24 scenes | same, multiband (4 levels) | 24/24 stitched, 24/24 within 5 px, mean reproj 1.36 px, PSNR 26.95 +/- 5.76 dB, SSIM 0.894 +/- 0.088, coverage 96.4% | same scenes, 0.05 dB below feather, 12% slower |
| 3 | synthetic, seed 2026, 12 scenes, overlap 12-25%, rotation +/-12 deg | same, feather | 12/12 stitched, only 5/12 within 5 px, median reproj 25.33 px, max 875.86 px, PSNR 21.24 +/- 8.44 dB, SSIM 0.746 | low overlap is silently wrong, see below |
| 4 | synthetic, seed 2026, 12 scenes, stress conditions | same, multiband | 12/12 stitched, 5/12 within 5 px, PSNR 21.26 +/- 8.23 dB, SSIM 0.742 | blending does not rescue bad geometry |
| 5 | synthetic, seed 2026, 24 scenes | SIFT 4000, reciprocal ratio 0.72, RANSAC 4 px, feather | 24/24 stitched, 24/24 within 5 px, mean reproj 0.128 px, max 2.826 px, PSNR 31.879 dB, SSIM 0.9687, coverage 96.46% | SIFT substantially improves feature distinctiveness on the standard suite. |
| 6 | synthetic, seed 2026, 12 scenes, overlap 12-25%, rotation +/-12 deg | same SIFT settings, feather | 12/12 stitched, 11/12 within 5 px, mean reproj 1.180 px, median 0.650 px, max 25.786 px, PSNR 28.390 dB, SSIM 0.9037, coverage 91.74% | One four-view scene remains above tolerance; see failure analysis. |

### Parameter checks made during development
- Re-solving the homography on the inliers after RANSAC reduced the mean
  reprojection error on six probe scenes from 0.79 px to 0.43 px; it is on by
  default.
- Sub-pixel corner refinement (`cornerSubPix`) made the estimate worse
  (0.43 px to 0.75 px mean on the same probes), because the ORB descriptors are
  computed at the unrefined positions, so it is not used.
- RANSAC thresholds of 4.0, 3.0 and 2.5 px were compared on the same probes;
  the differences were within noise, so the original 4.0 px is kept.

## 5. Failure analysis
At 30-55% overlap the pipeline is reliable but not perfect. The dominant error
source is chained drift: one pair in scene 0 was estimated with a 0.2 degree
rotation bias, which grew to 23 px at the far edge of the fourth view. Adding a
global refinement over all views (bundle adjustment on the homography
parameters) is the obvious next step and is not implemented.

At 12-25% overlap, the ORB baseline found enough consistent-but-wrong
correspondences between repeated facade windows for RANSAC to accept them. The
SIFT reciprocal matcher reduces this failure from seven incorrect scenes to one
scene above the 5 px tolerance. That remaining case is a four-view sequence with
large relative rotations between consecutive views; its mean displacement is
7.03 px and maximum is 25.79 px. Its pairwise inlier ratios and overlap NCC are
high, so neither descriptor consensus nor simple photometric correlation exposes
the residual drift. The result is a significant improvement, not a complete
solution; real-photo SIFT evaluation and a stronger global consistency check are
still needed.

## 6. Data
The standard and stress benchmarks render their own scenes; the seed and commands
are recorded above and in the CI benchmark artifact. The HPatches results in the
README were measured with the previous ORB matcher and have not yet been
re-evaluated with SIFT, so they must not be presented as SIFT performance.

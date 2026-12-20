# Methodology — Landmark & Campus Panorama Stitcher

## Feature extraction and matching
ORB detects local keypoints and computes binary descriptors. Brute-force Hamming matching is applied from the moving image to the current reference panorama. A ratio test rejects ambiguous matches.

## Geometric estimation
At least eight reliable matches are required. RANSAC estimates a projective homography and identifies inliers while rejecting inconsistent correspondences. The homography maps points in the moving image into the reference image plane.

## Canvas construction and blending
Transformed image corners determine output bounds. A translation shifts these bounds into positive canvas coordinates. The moving image is warped; the reference image is copied into its corresponding region. Non-overlapping pixels are retained and overlap pixels are averaged. A maximum canvas-pixel limit prevents unbounded allocations.

## Validation
Unit tests use deterministic synthetic texture and a translated view to exercise feature matching and stitching. Blank images, malformed inputs, missing paths, and insufficient image counts are tested. These tests do not establish quality on real landmark scenes.

## Evaluation protocol
Use licensed, ordered image sequences. Record capture device, resolution, overlap, and scene conditions. Report match count, RANSAC inlier ratio, reprojection error on manually checked correspondences, runtime, output dimensions, and qualitative seam/failure examples. Evaluate low-texture walls, repeated windows, moving objects, parallax, exposure variation, and large viewpoint changes separately.

## Experiment log
| Run | Data | Parameters | Results | Status |
|---|---|---|---|---|
| Synthetic unit tests | Deterministic generated texture | ORB defaults; RANSAC 4 px | Not executed in this environment | Pending |
| Real campus sequences | Not selected | — | — | Not run |

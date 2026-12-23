# 03. Landmark & Campus Panorama Stitcher

## Objective

## Overview

Stitching several overlapping photographs into one panorama. The project chains homographies
across N views, blends the overlap and reports the result against known geometry, both on
rendered scenes with exact ground truth and on real photographs with recorded homographies.

## Problem statement

A stitcher can fail in two ways: visibly, with a torn or doubled seam, or silently, with a
geometrically wrong panorama that still looks plausible. The second is what this project is
built to catch, by measuring against ground truth instead of judging by eye.

## Objectives

- Estimate the geometry between overlapping views and chain it across the set.
- Blend the overlaps without visible seams, with feathering and multi-band options.
- Measure the result against exact geometry, on synthetic scenes and on real photographs.
- Report the failure mode, which is silent geometric error rather than a clean rejection.

## Algorithms

Feature detection and matching (ORB or SIFT) with reciprocal Lowe-ratio matching, RANSAC
homography estimation per pair, and chaining of the pairwise homographies onto a common canvas.
Blending is feathering or a multi-band Laplacian pyramid. Evaluation compares the warped views
against the ground-truth homography and against the exact scene content.

## System architecture

`src/` holds matching, geometry, blending and the CLI; `scripts/` holds the synthetic scene
renderer, the benchmark and the HPatches evaluation. The three committed sample views are
produced by the same renderer the benchmark uses.
Combine overlapping photos of a wide scene into a single panorama.

## Pipeline
1. **Features** - SIFT keypoints and 128-value float descriptors per view (`src/features.py`).
2. **Matching** - brute-force L2 k-nearest-neighbour matching with Lowe's 0.72 ratio test in both directions; only reciprocal matches are kept.
3. **Geometry** - RANSAC homography per consecutive pair, then re-solved by least squares on the inliers; models with fewer than 30% inliers are rejected (`src/homography.py`).
4. **Chaining** - pairwise homographies are composed into the first view's frame.
5. **Compositing** - all views are warped onto one canvas sized from the projected corners, then blended either with distance-transform feathering or with multi-band (Laplacian pyramid) blending (`src/warp.py`).
6. **N images** - any number of views is accepted and matched in the order given (`src/stitch.py`).

## Results

Two evaluations are reported. The first is **synthetic and has exact ground truth**: a scene is rendered once, overlapping views are cropped from it with a known rotation and translation, the real stitcher runs on those views, and the result is compared with the exact geometry and the exact scene content. The second runs the same code on **real photographs from HPatches** (MIT licence), where the recorded homographies give the ground truth; it is reported further down.

Suite: 24 scenes, 2-4 views each (9 two-view, 10 three-view, 5 four-view), overlap 30-55%, view rotation up to +/-5 degrees, 720x540 px views, fixed seed **2026**.

| Blend | Scenes | Stitched | Within 5 px | Mean reprojection (px) | Median (px) | Max (px) | PSNR overlap (dB) | SSIM overlap | Coverage |
|---|---|---|---|---|---|---|---|---|---|
| feather | 24 | 24/24 | 24/24 | 0.13 | 0.05 | 2.83 | 31.88 +/- 2.37 | 0.969 +/- 0.018 | 96.5% |
| multiband | 24 | 24/24 | 24/24 | 0.13 | 0.05 | 2.83 | 31.66 +/- 2.25 | 0.964 +/- 0.018 | 96.5% |

- **Stitched** counts scenes where the pipeline returned a panorama without an error.
- **Within 5 px** counts scenes whose mean view displacement against the ground truth is at most 5 px; beyond that the misalignment is visible.
- **Mean reprojection** is the distance between each view's estimated and true position, sampled on a 25x25 grid per view, in panorama pixels.
- **PSNR / SSIM** compare the panorama with the ground-truth scene inside the overlap region, where two or more views contribute.
- **Coverage** is the fraction of ground-truth panorama pixels the result actually fills.
- Mean runtime per scene: 0.87 s (feather) and 0.91 s (multi-band), Python 3.10.12, OpenCV 5.1.0, NumPy 2.2.6. Both blends were re-measured on the current reciprocal-SIFT code on 23 Dec 2026; the committed `docs/results/benchmark.json` and `benchmark_stress.json` are those runs. Multi-band costs about 4 % more time and loses 0.2 dB of overlap PSNR for the same geometry, since blending cannot change where a view lands.

### Stress suite
The same code with much weaker conditions: 12 scenes, overlap 12-25%, rotation up to +/-12 degrees.

| Blend | Scenes | Stitched | Within 5 px | Mean reprojection (px) | Median (px) | Max (px) | PSNR overlap (dB) | SSIM overlap | Coverage |
|---|---|---|---|---|---|---|---|---|---|
| feather | 12 | 12/12 | 11/12 | 1.18 | 0.65 | 25.79 | 28.39 +/- 6.55 | 0.904 +/- 0.100 | 91.7% |
| multiband | 12 | 12/12 | 11/12 | 1.18 | 0.65 | 25.79 | 27.85 +/- 6.12 | 0.892 +/- 0.100 | 91.7% |

Switching from ORB to reciprocal SIFT matching is a substantial improvement on this controlled stress suite: the baseline achieved 5/12 scenes within 5 px, while SIFT achieves 11/12. All 12 scenes return a panorama, and the mean reprojection error falls from 48.03 px to 1.18 px. One difficult four-view scene still has a 7.03 px mean and 25.79 px maximum displacement. The low-overlap case is therefore much more reliable but not solved completely; a successful stitch must still not be treated as proof of geometric correctness. Pair diagnostics now include overlap NCC and projected horizontal positions to help investigate future failures.

### Reproduce
From this directory:

```bash
python scripts/benchmark.py --seed 2026 --scenes 24
python scripts/benchmark.py --seed 2026 --scenes 12 --overlap-min 0.12 --overlap-max 0.25 --max-rotation 12 --output docs/results/benchmark_stress.json
python scripts/export_examples.py
```

The full per-scene records are in `docs/results/benchmark.json` and `docs/results/benchmark_stress.json`, including every scene's overlap, rotation, match and inlier counts, and metrics.

### Example outputs
`docs/results/` holds three example scenes (input views plus the resulting panorama) and `blending_comparison.jpg`, which shows the same join with no blending, with feathering and with multi-band blending. The comparison pair carries a deliberate exposure difference between the two views so the join is visible; the scenes in the benchmark do not.

| Scene | Views | Overlap | Panorama | Reprojection (px) | PSNR (dB) | SSIM |
|---|---|---|---|---|---|---|
| scene_a | 3 | 0.45 | 1009x384 | 1.55 | 19.08 | 0.782 |
| scene_b | 2 | 0.40 | 772x374 | 0.76 | 24.32 | 0.889 |
| scene_c | 4 | 0.50 | 1202x401 | 0.53 | 26.19 | 0.913 |

### Real photographs: HPatches

HPatches (Balntas et al., CVPR 2017, MIT licence) provides 59 `v_*` sequences: six real photographs of the same scene from different viewpoints, with a recorded homography `H_1_i` that maps image 1 onto image `i`. Eight sequences were evaluated, 48 photographs in total, each 1380x914 px. They were chosen for the kind of textured facade, street and interior surfaces this tool is meant for: `v_bricks`, `v_courses`, `v_graffiti`, `v_london`, `v_posters`, `v_underground`, `v_wall`, `v_yard`. The dataset itself is not committed.

Two things are measured. **Pairwise alignment** compares the stitcher's own ORB plus RANSAC homography against the recorded truth for every image-`i`-to-image-1 pair. **Panorama alignment** stitches all six views and compares the chained transforms against the transforms implied by the truth; a second panorama is then built by placing the same photographs at the ground-truth geometry on the stitcher's canvas, and the stitched panorama is scored against it. The PSNR and SSIM figures below therefore measure how far the estimate drifts from the true geometry (ghosting and misalignment), not photometric accuracy.

| Sequence | Stitched | Mean reproj. (px) | Max view error (px) | PSNR overlap (dB) | SSIM overlap | Coverage |
|---|---|---|---|---|---|---|
| v_bricks | 2059x1061 | 9.07 | 274.47 | 25.59 | 0.870 | 99.9% |
| v_courses | 2018x1550 | 2.62 | 87.29 | 29.42 | 0.943 | 97.6% |
| v_london | 1777x1267 | 0.62 | 5.09 | 38.57 | 0.984 | 99.9% |
| v_underground | 2064x1224 | 0.53 | 7.74 | 40.74 | 0.993 | 99.9% |
| v_yard | 2756x2011 | 9.09 | 44.62 | 22.04 | 0.681 | 98.7% |
| v_posters | failed | - | - | - | - | - |
| v_wall | failed | - | - | - | - | - |
| v_graffiti | not evaluated | - | - | - | - | - |

- **8 sequences attempted, 5 stitched, 3 within 5 px** of the ground-truth geometry.
- Mean reprojection error **4.39 px**, median **2.62 px**, worst view **274 px**. Mean PSNR **31.27 +/- 7.26 dB**, SSIM **0.894 +/- 0.115**, coverage **99.2%**. Mean runtime **0.92 s** per six-view sequence.
- **Pairwise homographies: 32 of 35 pairs estimated.** Of those, **16** put every sampled point within 3 px of the truth. The median pair error is **1.05 px** and the mean is **48.2 px**, because a handful of pairs are catastrophically wrong: the worst is 54,655 px, on `v_underground` view 5, while that sequence's panorama still lands within 0.53 px of the truth. Mean inlier ratio 0.854.
- **`v_posters` and `v_wall` failed** with "Estimated homography is degenerate or implausibly scaled": one wrong pair in the chain is rejected, and the whole stitch stops rather than returning a panorama.
- **`v_graffiti` was not evaluated.** Its evaluation process was killed by the operating system before writing a record: six full-resolution views do not fit in the 1 GB of memory this machine had. It is counted as a failure above rather than dropped.

The real-data result is the same shape as the synthetic one, and worse: typical alignment is good, and the failure mode is silent geometric error rather than a clean rejection. On real photographs the tail is heavier, because a wrong homography can still be RANSAC-consistent on a textured facade.

Reproduce (the dataset is not committed; download `hpatches-sequences-release.zip` from the HPatches repository or the Hugging Face mirror, extract the eight sequences above, and point `--data-root` at them):

```bash
python scripts/evaluate_hpatches.py --data-root /path/to/hpatches-sequences-release --max-dim 0 --figure-sequences v_london v_underground
```

Records are in `docs/results/hpatches.json`; the example panoramas are in `docs/results/hpatches/`. Only the stitched output is committed, not the source views: the HPatches photographs are the dataset authors' images, this repository's MIT licence covers its own code and documentation rather than those photographs, and the panorama is a figure this code derives from them. Each sequence is evaluated in its own process so a six-view canvas only has to fit in memory once.

### Limitations
- **Near-planar scenes only.** The synthetic scenes are crops of one plane, and HPatches viewpoint sequences are real photographs of surfaces that a single homography describes well. Neither exercises parallax: a foreground object closer than the plane it is stitched against will ghost or tear, and nothing here measures that.
- **Error can accumulate along the chain.** Each pairwise homography carries a small error and composing them multiplies it. There is no global refinement or bundle adjustment. The standard SIFT suite's maximum sampled displacement is 2.83 px, but the hardest four-view low-overlap stress scene still reaches 25.79 px.
- **One low-overlap stress case remains above the 5 px correctness threshold** (see the stress suite). SIFT improves the 12-scene synthetic stress result to 11/12 within 5 px, but this is not a real-world reliability guarantee. HPatches has not yet been re-evaluated with SIFT.
- **Multi-band has not been re-evaluated with SIFT.** The previous ORB benchmark showed only a 0.05 dB difference between feather and multi-band because the views had nearly identical exposure; multi-band cost about 12% more time in that earlier run.
- **Black corners.** Rotated views do not fill the canvas rectangle, and the output is only trimmed to the covered bounding box, not to the largest inner rectangle.
- **Fixed parameters.** SIFT feature count (4000), reciprocal ratio threshold (0.72) and RANSAC threshold (4 px) are fixed across scenes. Rotations beyond +/-12 degrees per view were not tested.

## Setup
Python 3.10+. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python src/main.py data/input/left.jpg data/input/middle.jpg data/input/right.jpg -o data/output/panorama.jpg
```

The three input views are committed, so the command above runs on a fresh clone. They are
scene A from `scripts/export_examples.py` (three overlapping views of the same rendered scene),
not photographs; regenerate the set with that script if you want different geometry.

Options: `--blend {feather,multiband}`, `--multiband-levels`, `--ratio`, `--features`, `--ransac-threshold`, `--max-dim` (downscale inputs), `--no-crop`, `-q`.

The same entry point is available as a module: `python -m src.cli ...`.

## Tests

```bash
python -m pytest -q
```

The suite needs no external image files: every test image is generated in-process. It covers ratio-test matching against a known shift, homography recovery against a known rotation and translation, canvas sizing and translation offsets, both blend modes, graceful failure on flat or unrelated input, input validation for unreadable, too small and wrongly typed images, and the CLI.

## Layout
- `src/features.py` - SIFT detection and reciprocal ratio-test matching.
- `src/homography.py` - RANSAC estimation, inlier refit, transform chaining.
- `src/warp.py` - canvas geometry, warping, feather and multi-band blending.
- `src/stitch.py` - the N-image pipeline and image loading.
- `src/cli.py`, `src/main.py` - command line entry point.
- `scripts/benchmark.py` - synthetic benchmark with ground truth.
- `scripts/evaluate_hpatches.py` - real-photograph evaluation against HPatches ground truth.
- `scripts/synthetic_scene.py` - scene renderer and known view geometry.
- `scripts/metrics.py` - PSNR and SSIM.
- `scripts/export_examples.py` - writes the example images.
- `tests/` - pytest suite.
- `docs/results/` - measured results and example panoramas.
- `data/input/`, `data/output/` - local inputs and outputs (not committed).

## Responsible use and limitations
Use consented or appropriately licensed photographs. Do not publish panoramas of private locations or identifiable people without permission. The pipeline assumes a static scene and a rotating camera; moving objects, large parallax or strongly changing exposure between views are not handled.

## Future improvements

- Parallax is not handled: a foreground object closer than the plane being stitched will ghost
  or tear, and nothing here measures that.
- Cylindrical or spherical projection for wide captures, which a planar homography cannot cover.
- Exposure compensation across views, which currently relies on the blending weights alone.

## References

- HPatches, Balntas et al., CVPR 2017, MIT licence: `docs/dataset_sources.md`
- Dataset sources and licences: `docs/dataset_sources.md`
- Benchmark records: `docs/results/benchmark.json`, `docs/results/hpatches.json`

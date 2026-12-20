# 03. Landmark & Campus Panorama Stitcher

## Objective
Combine overlapping photos of a wide scene into a single panorama.

## Pipeline
1. **Features** - ORB keypoints and descriptors per view (`src/features.py`).
2. **Matching** - brute-force Hamming k-nearest-neighbour matching with Lowe's 0.75 ratio test.
3. **Geometry** - RANSAC homography per consecutive pair, then re-solved by least squares on the inliers (`src/homography.py`).
4. **Chaining** - pairwise homographies are composed into the first view's frame.
5. **Compositing** - all views are warped onto one canvas sized from the projected corners, then blended either with distance-transform feathering or with multi-band (Laplacian pyramid) blending (`src/warp.py`).
6. **N images** - any number of views is accepted and matched in the order given (`src/stitch.py`).

## Results

Evaluation is **synthetic and has known ground truth**. A scene is rendered once, overlapping views are cropped from it with a known rotation and translation, the real stitcher runs on those views, and the result is compared with the exact geometry and the exact scene content. **No real photo series has been used yet**, so these numbers describe behaviour on synthetic images only.

Suite: 24 scenes, 2-4 views each (9 two-view, 10 three-view, 5 four-view), overlap 30-55%, view rotation up to +/-5 degrees, 720x540 px views, fixed seed **2026**.

| Blend | Scenes | Stitched | Within 5 px | Mean reprojection (px) | Median (px) | Max (px) | PSNR overlap (dB) | SSIM overlap | Coverage |
|---|---|---|---|---|---|---|---|---|---|
| feather | 24 | 24/24 | 24/24 | 1.36 | 0.99 | 23.12 | 27.00 +/- 5.80 | 0.898 +/- 0.088 | 96.4% |
| multiband | 24 | 24/24 | 24/24 | 1.36 | 0.99 | 23.12 | 26.95 +/- 5.76 | 0.894 +/- 0.088 | 96.4% |

- **Stitched** counts scenes where the pipeline returned a panorama without an error.
- **Within 5 px** counts scenes whose mean view displacement against the ground truth is at most 5 px; beyond that the misalignment is visible.
- **Mean reprojection** is the distance between each view's estimated and true position, sampled on a 25x25 grid per view, in panorama pixels.
- **PSNR / SSIM** compare the panorama with the ground-truth scene inside the overlap region, where two or more views contribute.
- **Coverage** is the fraction of ground-truth panorama pixels the result actually fills.
- Mean runtime per scene: 0.32 s (feather), 0.36 s (multiband), Python 3.10.12, OpenCV 5.1.0, numpy 2.2.6.

### Stress suite
The same code with much weaker conditions: 12 scenes, overlap 12-25%, rotation up to +/-12 degrees.

| Blend | Scenes | Stitched | Within 5 px | Mean reprojection (px) | Median (px) | Max (px) | PSNR overlap (dB) | SSIM overlap | Coverage |
|---|---|---|---|---|---|---|---|---|---|
| feather | 12 | 12/12 | 5/12 | 49.38 | 25.33 | 875.86 | 21.24 +/- 8.44 | 0.746 +/- 0.178 | 85.8% |
| multiband | 12 | 12/12 | 5/12 | 49.38 | 25.33 | 875.86 | 21.26 +/- 8.23 | 0.742 +/- 0.176 | 85.8% |

This is the important failure result: at 12-25% overlap the pipeline **never raised an error**, yet 7 of the 12 panoramas are geometrically wrong, with up to 876 px of view displacement. The matcher locks onto repeated facade patterns, the wrong correspondences are still RANSAC-consistent, and nothing in the pipeline notices. Low-overlap input is therefore silently wrong, not rejected.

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

### Limitations
- **Synthetic only.** Scenes are rendered images and views are crops of one plane with a known rotation and translation. There is no parallax, no lens distortion, no real lighting and no handheld camera motion, so real photographs will behave differently.
- **Error accumulates along the chain.** Each pairwise homography carries a small error and composing them multiplies it. There is no global refinement or bundle adjustment, so the last view of a four-view panorama is the least accurate: the worst standard scene reaches 23 px at its far edge while the median scene stays at 0.99 px.
- **Low overlap fails silently** (see the stress suite). Overlap below roughly 30% is not rejected and can produce a confidently wrong panorama.
- **Blending choice barely matters here.** Feather and multi-band differ by 0.05 dB in this suite because the views have nearly identical exposure; multi-band costs about 12% more time.
- **Black corners.** Rotated views do not fill the canvas rectangle, and the output is only trimmed to the covered bounding box, not to the largest inner rectangle.
- **Fixed parameters.** ORB feature count (4000), ratio threshold (0.75) and RANSAC threshold (4 px) are not tuned per scene, and rotations beyond +/-12 degrees were not tested.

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

Options: `--blend {feather,multiband}`, `--multiband-levels`, `--ratio`, `--features`, `--ransac-threshold`, `--max-dim` (downscale inputs), `--no-crop`, `-q`.

The same entry point is available as a module: `python -m src.cli ...`.

## Tests

```bash
python -m pytest -q
```

The suite needs no external image files: every test image is generated in-process. It covers ratio-test matching against a known shift, homography recovery against a known rotation and translation, canvas sizing and translation offsets, both blend modes, graceful failure on flat or unrelated input, input validation for unreadable, too small and wrongly typed images, and the CLI.

## Layout
- `src/features.py` - ORB detection and ratio-test matching.
- `src/homography.py` - RANSAC estimation, inlier refit, transform chaining.
- `src/warp.py` - canvas geometry, warping, feather and multi-band blending.
- `src/stitch.py` - the N-image pipeline and image loading.
- `src/cli.py`, `src/main.py` - command line entry point.
- `scripts/benchmark.py` - synthetic benchmark with ground truth.
- `scripts/synthetic_scene.py` - scene renderer and known view geometry.
- `scripts/metrics.py` - PSNR and SSIM.
- `scripts/export_examples.py` - writes the example images.
- `tests/` - pytest suite.
- `docs/results/` - measured results and example panoramas.
- `data/input/`, `data/output/` - local inputs and outputs (not committed).

## Responsible use and limitations
Use consented or appropriately licensed photographs. Do not publish panoramas of private locations or identifiable people without permission. The pipeline assumes a static scene and a rotating camera; moving objects, large parallax or strongly changing exposure between views are not handled.

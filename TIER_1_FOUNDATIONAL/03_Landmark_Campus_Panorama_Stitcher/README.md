# Landmark & Campus Panorama Stitcher

## Objective

Combine overlapping photographs into a wider view using local feature correspondences and projective geometry. The tool is intended for ordered photo sequences captured from a mostly stationary viewpoint.

## Processing pipeline

1. Extract ORB keypoints and binary descriptors.
2. Match descriptors with Hamming distance and a Lowe-style ratio filter.
3. Estimate a moving-to-reference homography with RANSAC.
4. Transform image corners to calculate a bounded panorama canvas.
5. Warp the moving image and blend its overlap with the current panorama.
6. Repeat in the supplied image order for sequences containing more than two images.

## Setup

Python 3.10+:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

From this directory, pass at least two images in left-to-right capture order:

```bash
python src/main.py data/input/campus_01.jpg data/input/campus_02.jpg -o data/output/panorama.jpg
```

For multiple images, add further paths in capture order. The output directory is created automatically.

## Tests

```bash
pytest -q
```

Tests exercise synthetic overlapping texture, blank-image rejection, invalid input, and missing files. They are software checks, not a benchmark of visual quality on campus photographs.

## Evaluation plan

Capture or obtain a licensed set of overlapping image sequences with recorded order and approximate overlap. Evaluate feature-match count, RANSAC inlier ratio, reprojection error on manually verified correspondences, seam visibility, and processing time. Include failure cases such as low texture, repeated patterns, moving people, parallax, exposure changes, and insufficient overlap. Record dataset provenance and license before publishing results.

## Limitations

- A single homography models a planar scene or rotation about the camera center; nearby objects with parallax can create ghosting.
- Images must be supplied in a sensible capture order.
- Simple 50/50 overlap blending is not exposure compensation or seam optimization.
- The panorama is a visual mosaic, not a metrically calibrated 3D reconstruction.

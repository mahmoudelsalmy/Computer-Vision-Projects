# 06. Sports Court Line Detector & Top-Down Tactical View

Detects a tennis court in a photograph from the stands, recovers its four corners
from the painted lines, and rectifies the frame into a top-down view at the
court's true proportions. The rectified view is the coordinate frame a tactical
analysis needs: positions can be reported in metres on the court instead of
pixels in a skewed frame.

## Dataset

Two sources, kept apart:

- **Real frames.** The Kaggle tennis court keypoint dataset
  (`zakariaelghazi/tennis-court-keypoint-detection`, CDLA-Permissive-1.0), 2,211 valid annotated
  frames with 14 court keypoints each, mapped to this project's doubles-court model.
  It is downloaded by hand from the dataset page and unpacked so that it holds
  `images/valid/*.jpg` and `labels/valid/*.txt`; `scripts/evaluate_real.py --dataset <root>`
  scores it, and `docs/real-data.md` records the licence, the keypoint mapping and the exact
  command.
- **Synthetic scenes.** The project's own renderer with exact ground truth, used by
  `scripts/benchmark.py`. Synthetic and real numbers are never mixed.

No dataset image is committed.

## Pipeline

```
frame -> line mask -> Hough segments -> merged lines -> candidate quads
      -> template scoring -> edge refinement -> homography -> top-down view
```

1. **Line mask** (`src/lines.py`). A white top-hat on both luminance and the
   per-pixel minimum colour channel isolates thin bright structures, then the
   response is divided by the local background brightness. A relative threshold
   is what keeps the far baseline, which is often dimmer than the near lines.
2. **Lines.** Probabilistic Hough segments are merged into infinite lines by
   angle and *perpendicular* distance, and each line is refitted by total least
   squares through its members.
3. **Candidate quads** (`src/detect.py`). Every pair of lines is intersected, and
   every set of four lines is enumerated with all three pairings. Degenerate
   quads are rejected and the rest are ranked by how much of each edge lies on
   paint.
4. **Template scoring.** The known court model (nine painted lines) is warped
   through each candidate homography and scored line by line. Averaging per line
   rather than per pixel stops the long sidelines from outvoting the short
   service lines, which is what catches a quad that has the right width but the
   wrong length.
5. **Refinement.** Each edge is refitted through its supporting paint pixels and
   the quad is rescored.
6. **Rectification** (`src/render.py`, `src/court.py`). The corners are mapped to
   a canvas whose size comes from the court's regulation proportions, so the
   output is never distorted by a hardcoded width and height.

## Court model

## Overview

Finds a tennis court in a broadcast frame from its painted lines and warps the frame to the
court's true proportions, so a tactical view can be drawn on top.

## Problem statement

The court is a known metric object: its lines have fixed lengths and angles. That makes the
problem a model-fitting one rather than a segmentation one, but it also creates a specific
failure: the singles court is a valid court whose width is 0.75 of the doubles width, so a
detector can lock onto the wrong one and still be geometrically consistent.

## Objectives

- Detect the court from painted lines and fit the doubles court model.
- Warp to a top-down view with correct proportions.
- Measure on real broadcast frames, not only on synthetic ones.
- Understand and document the failure mode instead of tuning until a number improves.

## Algorithms

Line segment extraction and merging, quadrilateral shortlisting by edge support, and scoring
each candidate against a labelled court-model mask under four canvas assignments. Corner
refinement follows the winning candidate, and the best score above a threshold becomes the
detection.

## System architecture

`src/` holds line extraction, the court model, geometry, scoring and rendering. `scripts/`
holds the synthetic benchmark and the real-frame evaluation. `docs/methodology.md` records every
attempt and its measurement, including the ones that failed.

The court is a regulation doubles tennis court. Dimensions follow the ITF Rules
of Tennis 2023, Rule 1 ("The Court"):

| Quantity | Value |
|---|---|
| Court length | 23.77 m |
| Doubles width | 10.97 m |
| Singles width | 8.23 m |
| Service line from the net | 6.40 m |
| Line width | 50 mm |
| Net height at posts / centre | 1.07 m / 0.914 m (Rule 2) |

Source: International Tennis Federation, *Rules of Tennis 2023*,
<https://www.itftennis.com/en/about-us/governance/rules-and-regulations/>.

The top-down canvas is `round(23.77 * scale)` by `round(width * 10.97 / 23.77)`
pixels, so its aspect ratio is the court's own 2.167:1 at any scale.

## Results

Measured on 100 synthetic frames with exactly known camera poses. The numbers
below come from `docs/results/benchmark.json`, written by the command in the next
section.

| Metric | Value |
|---|---|
| Cases | 100 (34 easy, 33 medium, 33 hard) |
| Court detected | 100 / 100 |
| Detection success, mean corner error <= 8 px | 89 / 100 (89.0%) |
| Corner error, mean | 9.54 px |
| Corner error, median | 1.08 px |
| Corner error, p95 | 63.7 px |
| Court quad IoU, mean | 0.965 |
| Top-down SSIM, mean | 0.880 (ceiling for the same frames: 0.891) |
| Top-down line F1, mean | 0.664 (ceiling: 0.719) |
| Runtime, mean | 1.21 s per 1280x720 frame |

| Difficulty | Cases | Success (<= 8 px) | Median corner error | Mean SSIM | SSIM ceiling |
|---|---|---|---|---|---|
| easy | 34 | 32 (94%) | 1.08 px | 0.898 | 0.911 |
| medium | 33 | 28 (85%) | 0.88 px | 0.891 | 0.901 |
| hard | 33 | 29 (88%) | 1.35 px | 0.849 | 0.859 |

The 11 failures are listed in `docs/results/benchmark.json` under `failures`,
with case index, seed and error. They are cases where a quad built from the
wrong line (typically the net cord or a service line instead of a baseline)
scored higher than the true one; the error ranges from 22 px to 145 px.

### Real broadcast photographs

The same detector, unchanged, on 60 real broadcast frames from the Tennis Court
Keypoints dataset (`docs/real-data.md`), scored against its 14 annotated court
keypoints. Only the four annotated doubles-court corners are used for the corner
metrics; line F1 is measured against the nine model lines drawn through the
annotated keypoints, in the image plane.

| Metric | Synthetic (100 rendered cases) | Real (60 broadcast frames) |
|---|---|---|
| Court detected | 100 / 100 | 44 / 60 (73.3%) |
| Detection success, mean corner error <= 8 px | 89 / 100 (89.0%) | 12 / 60 (20.0%) |
| Corner error, mean | 9.54 px | 120.0 px |
| Corner error, median | 1.08 px | 68.3 px |
| Corner error, p95 | 63.7 px | 343.4 px |
| Court quad IoU, mean | 0.965 | 0.706 |
| Line F1, mean | 0.664 (ceiling 0.719) | 0.580 (ceiling 0.542) |
| Runtime, mean | 1.21 s per 1280x720 frame | 1.74 s per 1280x720 frame |

The two rows use the same metrics, tolerance and canvas. The synthetic line F1 is
the top-down variant; the real one is measured in the image plane because a real
frame has no clean top-down reference, and the top-down variant on real frames is
dominated by image content rather than by alignment (its own oracle scores 0.288).

This is the honest picture: on real broadcast frames the detector finds a court
in 44 of 60 frames, but only 12 of those land within 8 px, and the median error
among detections is 68 px. It is a long way from the synthetic 89%. The causes
are the ones the synthetic renderer does not model: advertising boards and stand
furniture give long, bright, straight edges that outrank the paint; players and
ball boys occlude the lines; the surface is often close in brightness to the
paint under floodlights; and broadcast cameras are zoomed and panned between
frames. No parameter was tuned on these frames, and the numbers are reported as
measured.

**The synthetic evaluation.** Every frame is rendered from a randomly sampled
pinhole camera pose looking at the court, so the projected corners and the exact
top-down view are known in closed form. That makes the reference exact, and it
also means the benchmark measures the geometry of the pipeline on rendered
courts, not its behaviour on real photographs. Surface colour, line wear,
lighting gradients, shadows, clutter, defocus, noise and the net are randomised
to keep the frames from being trivially easy, but a real camera adds effects this
renderer does not model: lens distortion, rolling shutter, motion blur, strong
specular highlights and paint that has been repainted in patches.

SSIM is reported next to its per-case ceiling, the score obtained by warping the
same frame with the *true* homography. The ceiling is below 1.0 because the
produced view carries the frame's noise and clutter while the reference is a
clean render. The gap between the two numbers is the part of the loss caused by
detection error. SSIM is also dominated by the large uniform playing surface, so
a wrong quad can still score 0.85; corner error and IoU are the primary metrics.

### Reproduce

```bash
pip install -r requirements.txt
python scripts/benchmark.py --cases 100 --seed 20261220 --out docs/results
```

Fixed seed `20261220`; case `i` uses seed `(20261220 + i * 7919) mod 2**31-1` and
cycles through the easy, medium and hard presets. `--resume` continues an
interrupted run from `docs/results/benchmark_cases.jsonl`.

### Example output

`docs/results/` holds three images per saved case: the input frame
(`*_input.jpg`), the frame with detected lines and the court quad
(`*_detection.jpg`), and the produced top-down view with the court model
overlaid (`*_topdown.jpg`).

## Usage

```bash
# automatic detection
python src/main.py path/to/frame.jpg -o data/output/topdown.png

# manual corners, in court order: two on one baseline, then the other baseline
python src/main.py frame.jpg --corners "120,80;900,100;880,420;100,400"

# debug overlays and machine-readable output
python src/main.py frame.jpg --debug-dir data/output --json
```

`--corners` takes image pixels in the order top-left, top-right, bottom-right,
bottom-left of the court as it appears in the frame, i.e. corners 0 and 1 must
lie on the same baseline. Manual corners bypass detection entirely.

### When the manual fallback is needed

Automatic detection assumes the four court boundary lines are visible and
reasonably long. Use `--corners` when:

- a boundary line is occluded by players, furniture or a camera mast, or has
  worn away;
- the court is cropped so that a corner is outside the frame;
- the paint is a colour close to the surface, or the surface is white or grey;
- the camera is so oblique that one baseline is only a few dozen pixels long;
- there are strong competing straight edges, such as a fence, a neighbouring
  court or stand railings, crossing the court.

## Layout

```
src/court.py       court model, canvas proportions, template rendering
src/lines.py       line mask, Hough segments, line merging
src/geometry.py    corner ordering, quad validation, homographies
src/detect.py      candidate generation, template scoring, refinement
src/render.py      top-down rendering and overlays
src/synth.py       synthetic scene generator with known camera pose
src/metrics.py     SSIM and line-mask F1
src/cli.py         command line interface
src/main.py        entry point (python src/main.py ...)
scripts/benchmark.py  reproducible synthetic benchmark
scripts/evaluate_real.py  evaluation against annotated keypoints on real frames
tests/             pytest suite, no external images required
docs/results/      benchmark and real-data reports, example images
docs/real-data.md  the real dataset, its licence and the keypoint mapping
data/input/        place original inputs here (not committed)
data/output/       generated results (not committed)
```

## Tests

```bash
python -m pytest tests -q
```

The suite covers homography recovery from known correspondences, the canvas
aspect ratio, line detection on a rendered court, behaviour with no lines and on
pure noise, invalid and degenerate corner sets, empty input, and an end-to-end
run of the benchmark script. No external image files are used.

## Limitations

- On real broadcast frames the dominant failure is selecting the singles court
  rather than the doubles boundary: most failing detections have side ratios of
  0.67-0.80 on the width pair, which is 8.23 / 10.97 m. `docs/methodology.md`
  records the measurement, and two scoring fixes that were tried and measured
  without a held-out improvement.
- The court must be a doubles tennis court; the model is not configurable for
  other sports or for a singles-only layout.
- The camera is assumed to be a pinhole with no lens distortion. A fisheye or a
  strongly distorted wide-angle frame will bias the homography.
- Detection uses painted lines only. Unmarked surfaces, indoor courts with
  advertising painted inside the lines, and multi-court frames can produce the
  wrong quad; the scoring is designed to prefer the doubles boundary but it is
  not guaranteed.
- The top-down view is a planar warp: anything above the court plane (players,
  the net, the ball in flight) is projected onto the ground and stretched.
- The synthetic benchmark is an upper bound on what real photographs give: the
  real-frame evaluation above reaches 12 of 60 frames within 8 px, against 89 of
  100 on rendered courts.

## Responsible use

Use photographs you have the right to use. Do not publish images of identifiable
people without consent. This is an educational computer-vision project, not a
certified measurement or officiating system.

## Future improvements

- The measured failure is selecting the singles court, and four candidate-generation and ranking
  attempts have been measured and reverted. The next attempt has to change what the score
  rewards, which is a redesign rather than a filter.
- Real-frame success is 12 of 60 frames within 8 px; that is the number to move.
- Temporal consistency across a rally, which a single-frame detector cannot use.

## References

- Kaggle tennis court keypoint dataset, CDLA-Permissive-1.0: `docs/dataset_sources.md`
- Failure analysis and the four negative results: `docs/methodology.md`
- Measured results: `docs/results/`

# Methodology — Pilgrim ID & Luggage-Tag Rectifier

## Problem

A card photographed by hand is rotated, viewed at an angle, and lit unevenly:
mixed colour temperature, a shadow cast by the phone or the photographer, a
specular highlight on the laminate, vignetting from the lens. Both the geometry
and the illumination have to be corrected before the print can be read.

## Stages and why they are in this order

1. **Detection.** Four candidate families are searched, because each fails on a
   different scene: luminance Canny (plain surface, low contrast), per-channel
   Canny (boundary differs in colour but not brightness — a coloured header band
   against a dark surface), Otsu regions (card clearly brighter or darker than
   everything else), and the complement of the border-connected weak-gradient
   region (recovers the card as one object when an internal boundary is stronger
   than part of the outer edge).

   Candidates are filtered on area, convexity, aspect, fill ratio (a convex card
   contour cannot exceed its quadrilateral's area), contrast against a ring
   around the quad, and boundary strength relative to the image's own gradient
   scale. Survivors are ranked by
   `area x fill x rectangularity x (0.35 + contrast) x (0.35 + interior detail)`,
   with penalties for quads touching the frame border and, for the flood-fill
   family, for irregular shapes.

   The winner is refined twice: each side is sampled and searched perpendicular
   to the side for the gradient maximum, then lines are fitted to those hits and
   intersected. The refined quad replaces the original only if its boundary
   support actually improves, so a quad that is already on the ridge is left
   alone. This is what takes the median corner error to 1.25 px.

2. **Rectification.** A homography maps the ordered corners to a canonical
   landscape canvas. The output width follows the measured card width so
   resolution is not thrown away; the height comes from the canonical aspect.
   Corner order is computed by sorting around the centroid, which survives
   rotation past 45 degrees, and the labelling is rotated so the longer side pair
   is horizontal.

3. **White balance.** Three estimators are available and measured
   (`docs/results/benchmark.md`). Shades-of-gray is the default because it
   removes the most paper cast on this data and does not assume a neutral
   average, which a card with a coloured header band violates. Saturated pixels
   are excluded from the white-patch estimate so specular highlights do not set
   the white point.

4. **Flattening.** A wide Gaussian over the luminance channel estimates the
   illumination field; dividing by it and rescaling to the original mean
   removes shadows and vignetting without changing exposure. The gain is
   achromatic, so the cast is left to the white balance stage.

5. **Local contrast.** CLAHE on the L channel of LAB. It raises the measured
   label-region contrast and entropy the most, and it is the one stage that does
   not help text recognition on this data (see the experiment log), so it is
   switchable.

6. **OCR (optional).** Tesseract via `pytesseract`, `--psm 6`. The stage is
   skipped when no engine is installed; nothing in the pipeline depends on it.

## Benchmark design

`scripts/benchmark.py` renders cards with known corners, known label text and a
known label box, photographs them virtually into scenes with randomised mixed
lighting, and measures:

- detection rate and rectification success rate (mean corner error <= 5 px),
- mean, median, 90th percentile and worst corner error in pixels,
- label-region RMS contrast, Shannon entropy, Michelson contrast and residual
  paper cast, before and after each enhancement configuration,
- character error rate before and after enhancement when an OCR engine exists.

The seed, the exact command, the environment versions and every per-case record
are written into `docs/results/benchmark.json`. Corner error is measured in
pixels of the rendered scene, against the ground-truth corners after the same
corner-ordering rule is applied to both.

Synthetic data was chosen deliberately: real identity documents and tag
photographs are sensitive and cannot be published, so a generator with exact
ground truth is the only honest way to report numbers that can be reproduced by
anyone who clones the repository.

## Experiment log

| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| 1 | 120 synthetic scenes, seed 20261220 | default detection | corner error mean 1.74 px, median 1.25 px, 95.8% <= 5 px | 0 detection failures |
| 2 | same | 12 enhancement configurations | default raises label entropy +0.864 bits, RMS contrast +3.78, paper cast -0.226 | shades-of-gray removes 92.6% of the cast |
| 3 | same | OCR before/after | CER 0.0197 -> 0.0273 | CLAHE costs accuracy; see run 4 |
| 4 | 60 scenes, seed 20261220 | OCR per stage | rectified 0.0182, shades+flatten 0.0126, +CLAHE 0.0239, gray-world+flatten+CLAHE 0.0253 | flatten+WB is the OCR-favourable configuration |

## Failure analysis

The worst case in the benchmark (15.09 px) is a scene where the coloured header
band has almost no contrast against the surface, so the detector places the top
edge slightly inside the card. Three failure modes account for every case above
5 px:

1. A header band or photo box with stronger contrast than the outer edge, which
   pulls one side inward.
2. A shadow whose gradient is comparable to the card edge, which displaces a
   side outward by a few pixels.
3. A specular highlight on a corner, which erases the corner evidence and lets
   the two adjacent lines intersect short of the true corner.

All three degrade gracefully: the warp still produces a usable card, and the
corner error stays below 16 px. None of them produce a silently wrong output
that a user would not notice when the rectified card is displayed.

## Reproducing

```bash
python scripts/benchmark.py --cases 120 --seed 20261220 --out docs/results
python -m pytest tests -q
```

## Real-data evaluation: CORD v2 (2026-12-21)

The synthetic benchmark can measure corner error because it knows the true
corners. It cannot say anything about real photographs. CORD v2 supplies real
receipt photographs with per-line and per-word quads, which is enough to measure
the rectification and enhancement stages on real imagery without inventing ground
truth.

Protocol:

- Bounded subset: 40 receipts from the validation split (100 receipts), fetched
  by `scripts/fetch_cord.py`; 370 lines survive the filters.
- Filters: line height (mean of the left and right sides of the quad) at least
  10 px, and at least three characters of annotated text after normalisation.
  Lines whose quad fails `rectification.validate_quad` (area below 400 px^2,
  side below 8 px, non-convex) are skipped, and the skip is silent by design -
  they are too small to carry text.
- Geometry: the annotated quad is warped with `warp_to_canonical` at the aspect
  the quad itself implies, so the warp is a pure de-skew with no forced ID-1
  aspect. Skew is the angle of the best-fit line through the word centres,
  measured in the original image and again after mapping the same centres through
  the homography.
- Text: Tesseract 4.1.1, `eng`, `--psm 7`, input upscaled to a 42 px line height
  (factor clamped to 4). Three states: raw axis-aligned crop of the quad,
  rectified crop, rectified plus the default enhancement chain (shades-of-gray,
  flatten, CLAHE). CER is Levenshtein distance over the normalised reference
  length; normalisation upper-cases and removes everything that is not A-Z, 0-9
  or a space.

Results (reproduce with `python scripts/evaluate_real_rectification.py`):

- mean absolute tilt 1.415 deg -> 0.267 deg, median 0.90 -> 0.06, 90th percentile
  3.59 -> 0.53, share within 1 deg 0.53 -> 0.97; 277 lines improved, 8 worsened.
- CER: raw 0.1493, rectified 0.1281, rectified + enhancement 0.1518; exact
  matches 223, 224, 210 of 370.

Reading: rectification helps real OCR by about 14% relative, and CLAHE costs
accuracy here exactly as it did on the synthetic cards. The eight worsened lines
are the ones where the quad is slightly loose around a short line, so the warp
adds a little shear; with 370 lines that is within the noise of a per-line
measurement, and it is reported rather than dropped.

What this does not measure: corner detection on receipts (the annotated quad is
the input), identity-document imagery, and price tags. CORD is receipts.

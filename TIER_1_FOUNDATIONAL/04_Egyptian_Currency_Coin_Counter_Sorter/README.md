# 04. Egyptian Currency Coin Counter & Sorter

Detect scattered Egyptian coins in an overhead photograph, measure each coin's
diameter against a calibrated scale, assign a denomination from a configured
table of coin sizes, and total the value.

The project reports measured results on public coin photos and on a synthetic
ground-truth benchmark. On the public photos it detects coins reliably but
assigns denominations poorly; the [Results](#results) section states both and
explains why.

## Pipeline

## Overview

Counts Egyptian coins in a photograph and totals their value. The pipeline detects coin
circles, measures their diameter against a calibrated scale, assigns each one a denomination
from its size, and reports the total with an annotated image.

## Problem statement

Diameter is the only physical quantity the pipeline uses, and adjacent denominations are 1 to
2 mm apart, so a small measurement error turns into a wrong denomination rather than a slightly
wrong size. On real photographs the diameter error is about 3 mm, which is why public-photograph
accuracy is low and is reported as low.

## Objectives

- Detect every coin in the frame and measure its diameter precisely.
- Assign a denomination only when the measurement supports it, and say "unassigned" otherwise.
- Report accuracy on a synthetic benchmark with exact sizes and on real photographs separately.
- Measure what would be needed to close the real-photograph gap rather than guessing.

## Algorithms

Hough circle detection for candidates, then an algebraic least-squares circle fit on the
gradient pixels within 3 px of the circumference, trimmed once at a 1.5 px residual and accepted
only when inliers cover 45 % of the circumference. Foreshortened coins are measured on the major
axis. Assignment compares the measured diameter with the nominal diameters in
`data/coin_sizes.json` and accepts the nearest within tolerance. `scripts/analyse_appearance.py`
measures whether face saturation adds the signal diameter lacks.

## System architecture

`src/coin_counter/` holds detection, measurement, assignment and counting as separate modules,
with the denomination table as data rather than code. `scripts/` holds the synthetic and public
evaluations, the oblique benchmark and the appearance analysis.

1. Convert to grey and apply a median blur.
2. Detect circles with the gradient Hough transform (`cv2.HoughCircles`).
3. Convert each radius to a diameter in millimetres using a scale factor.
4. Assign the nearest configured denomination, accepted only within a tolerance.
5. Sum the accepted values and write an annotated image.

The default Hough settings now use the operating point selected by
`scripts/tune_params.py` on the training split (blur 5, dp 1.5, minimum centre
distance 110 px, accumulator threshold 35, radius 35–110 px). These are the
same settings recorded in the public evaluation report; validation and test
images were not used to select them. You can still override every setting from
the command line.

The detector remains classical Hough-circle detection; sub-pixel and
foreshortening-aware diameter refinements are applied after candidate detection.

## Setup

Python 3.10 or newer. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Denomination data

`data/coin_sizes.json` holds the circulating Egyptian pound coins. Diameters are
the only physical quantity the pipeline uses.

| Label | Coin | Value (EGP) | Diameter (mm) | Tolerance (mm) | Source |
|---|---|---|---|---|---|
| `5piastres` | 5 piastres | 0.05 | 18.0 | 0.9 | Numista N# 1827, N# 15646 |
| `10piastres` | 10 piastres | 0.10 | 19.0 | 0.9 | Numista N# 11709 |
| `25piastres` | 25 piastres | 0.25 | 21.0 | 0.9 | Numista N# 13799 |
| `50piastres` | 50 piastres | 0.50 | 23.0 | 0.9 | Numista N# 9329 |
| `1pound` | 1 pound | 1.00 | 25.0 | 0.9 | Numista N# 9330 |

Sources are the Numista catalogue entries, which give the diameter, mass and
composition of each type:

- 5 piastres: <https://en.numista.com/1827> (2004, aluminium bronze, 18 mm) and
  <https://en.numista.com/15646> (2008, copper plated steel, 18.0 mm).
- 10 piastres: <https://en.numista.com/11709> (2008, nickel plated steel, 19 mm).
- 25 piastres: <https://en.numista.com/13799> (2008-2025, nickel plated steel, 21 mm).
- 50 piastres: <https://en.numista.com/9329> (2007-2025, brass plated steel, 23 mm).
- 1 pound: <https://en.numista.com/9330> (2005-2022, bimetallic, 25 mm).

Verification status per entry:

- 25, 50 piastres and 1 pound are confirmed by the Numista entry and by the
  composition table in the Wikipedia article on the Egyptian pound.
- 10 piastres is confirmed by Numista; it is rarely seen in circulation.
- 5 piastres is **less certain**: Numista gives 18.0 mm for both the 2004 and the
  2008 types, while the Wikipedia table gives 17 mm for the 2004-2008 type. The
  file records 18.0 mm and marks the entry `"verification": "verified with
  caveat"`. Treat it as uncertain by about half a millimetre.

Two further points are recorded in the file rather than hidden:

- The 2005 brass 50 piastre type is also 25 mm (Numista N# 22584), the same as
  the 1 pound coin, so those two cannot be separated by diameter at all. Only the
  2007-onward 23 mm type is modelled.
- The 1993 25 piastre type is 25 mm; only the 2008-onward 21 mm type is modelled.

### Tolerance

`tolerance_mm` is the largest accepted difference between a measured diameter and
the nominal one. Adjacent denominations here are 1-2 mm apart, so the tolerance
must stay below half that gap: above it, one measurement could satisfy two
denominations. The configuration loader rejects such a file, and also rejects two
denominations with the same diameter.

The value 0.9 mm is the largest setting that keeps every measurement between two
classes rejected rather than arbitrarily assigned to one of them. Raising it
accepts more worn or partially occluded coins but starts assigning coins to the
wrong neighbour; lowering it rejects more coins as unassigned. Rejected coins are
reported, never added to the total, so the failure is visible rather than silent.

## Getting the evaluation data

The datasets are not committed. `scripts/fetch_data.py` downloads them from the
Kaggle public API, which serves these two without credentials:

```bash
python scripts/fetch_data.py          # both datasets
python scripts/fetch_data.py --name osama
python scripts/fetch_data.py --overwrite   # replace an existing data/raw/ extraction
```

| Dataset | Contents |
|---|---|
| `osamaomargaweesh/egyptian-coins` | 99 images, 42 distinct source photos each augmented three times (flip, brightness). 640x640, scattered piles of 5-8 coins on a wooden table, COCO boxes for 3 classes: `quarter` (0.25 EGP), `half` (0.50), `one` (1.00). 633 boxes. CC BY 4.0. |
| `amrable/egyptian-coins` | 14 JPEG photographs, no labels, no annotations, no metadata. Not used for measurement; only inspected. |

`scripts/fetch_data.py` unpacks them under `data/raw/`, which is git-ignored.
The archives are third-party files, so unpacking does not use
`ZipFile.extractall`: every member is checked before anything is written,
absolute paths, `..` traversal, symlinks and special files are rejected, and an
existing extraction is only replaced when `--overwrite` is passed.
`docs/dataset.md` describes what each one actually contains and what it can and
cannot measure.

## Usage

```bash
# known scale, 0.2 mm per pixel
python src/main.py photo.jpg --mm-per-pixel 0.2

# scale from a reference object 120 px across that is really 25 mm
python src/main.py photo.jpg --reference-px 120 --reference-mm 25

# full per-coin JSON and a custom output path
python src/main.py photo.jpg --mm-per-pixel 0.2 --json -o data/output/annotated.jpg
```

The annotated image is written to `data/output/coins.jpg` unless `-o` is given.
Coins that are detected but not accepted by any denomination are drawn in red and
reported as `"unassigned"`; they do not contribute to the total.

Detection parameters can be overridden with `--param2`, `--param1`, `--dp`,
`--min-dist`, `--blur`, `--min-radius` and `--max-radius`. They matter: see the
tuning note in [Results](#results). `--min-dist` should sit near the smallest coin
diameter in pixels, otherwise a single coin yields several detections.

## Results

All numbers below were produced by the scripts in this repository on the data
described above. Nothing here is estimated.

### Public photos

Setup: the `valid` and `test` splits of the Roboflow export, 13 images and 84
labelled coins, which the parameter tuning never saw. Detection parameters
`param2=35, min_dist=110, blur=5, dp=1.5, radius 35-110 px`, chosen on the
training split. A detection counts as correct when its centre falls inside the
coin's annotated box, which measures localisation separately from size.

| Metric | Value |
|---|---|
| Coins | 84 |
| True positives / false positives / false negatives | 83 / 0 / 1 |
| Precision | 1.000 |
| Recall | 0.988 |
| F1 | 0.994 |

Size and denomination, under two scale protocols:

| Metric | Box scale | Fitted scale |
|---|---|---|
| Diameter mean absolute error | 5.15 mm | 2.86 mm |
| Diameter median absolute error | 5.27 mm | 1.73 mm |
| Diameter 90th percentile absolute error | 8.28 mm | 7.99 mm |
| Diameter bias | +2.95 mm | -0.68 mm |
| Denomination accuracy | 1.2% | 19.3% |
| Coins left unassigned | 68.7% | 44.6% |
| Total-value mean absolute error per image | 2.61 EGP | 2.13 EGP |

The two protocols differ only in where the millimetres-per-pixel factor comes
from, because no image in this dataset carries a scale reference:

- **Box scale**: per image, the median of (box size / nominal diameter). This is
  what a reference object would give if the annotations were the reference, so it
  carries any bias between a drawn box and the coin inside it. The boxes here are
  systematically smaller than the coins, which is why this protocol reports a
  +3 mm bias and a 1.2% accuracy.
- **Fitted scale**: per image, the least-squares scale over the matched pairs.
  This removes the absolute scale from the measurement and leaves the noise in
  the measured diameters, which is what denomination assignment depends on.

For comparison, the inherited default parameters (`param2=35, min_dist=35,
radius 12-180 px`) on the same images give precision 0.322, recall 0.988, F1
0.485 and 9.6% denomination accuracy: 175 false positives, several per coin. The
tuned setting removes them. Full sweep in `docs/results/param_sweep.json`.

### Synthetic benchmark

The public photos are labelled for only three denominations and carry no scale
reference, so they cannot measure absolute value error. `scripts/synthetic.py`
renders scenes where every coin's diameter, position and denomination are exact:
fronto-parallel discs with metal colour, a lighting gradient, embossed marks, a
wood-grain background, blur, sensor noise and vignetting, at 0.2 mm per pixel.
Coins are 0.05 to 1.00 EGP, 6 per scene, diameters jittered by up to 0.25 mm.

20 scenes, 120 coins, same detection parameters as above:

| Metric | Value |
|---|---|
| True positives / false positives / false negatives | 120 / 0 / 0 |
| Precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| Diameter mean absolute error | 0.304 mm |
| Diameter median / 90th percentile absolute error | 0.27 mm / 0.51 mm |
| Diameter bias | -0.25 mm |
| Denomination accuracy | 98.3% |
| Coins left unassigned | 0.8% |
| Total-value mean absolute error per scene | 0.005 EGP |
| Total-value mean absolute relative error | 0.4% |

With the scale deliberately 2% wrong, as a calibration-error probe: denomination
accuracy 94.2%, diameter MAE 0.313 mm, value MAE 0.017 EGP per scene. The method
tolerates a few percent of scale error because the tolerance band is wider than
that.

### Oblique-view geometry diagnostic

A separate controlled benchmark compares the current Hough-circle diameter estimate
with the major axis of a fitted ellipse when an isolated synthetic coin is viewed
at an oblique angle:

```bash
python scripts/benchmark_oblique.py --angles 0 15 30 45 60 \
    --output docs/results/oblique_geometry.json
```

The benchmark covers five requested diameters (90, 95, 105, 115 and 125 px) at
each angle, for 25 cases. It records the actual rasterized diameter, projected
minor axis, both measurements and their absolute errors. Odd requested diameters
are rasterized to the next lower even pixel diameter.

The benchmark now also reports a `pipeline` column: the diameter the package itself
returns for the same rendered coin, which uses the sub-pixel circle fit and falls
back to the ellipse major axis when the outline is clearly foreshortened.

| Tilt | Hough circle | Ellipse major axis | Pipeline |
|---|---|---|---|
| 0° | 2.80 px | 2.95 px | 2.39 px |
| 15° | 2.40 px | 2.93 px | 0.94 px |
| 30° | 7.20 px | 2.92 px | 3.31 px |
| 45° | not detected | 2.98 px | not detected |
| 60° | not detected | 3.04 px | not detected |

The pipeline beats the raw Hough radius at 0°, 15° and 30°; at 45° and 60° the
circle Hough stage does not detect the coin at all, so no measurement stage runs.
The ellipse-only column bypasses detection entirely and is therefore not
comparable at those angles.

This is a geometry diagnostic using isolated coins and orthographic foreshortening.
It is not a real-photo evaluation, does not model perspective, occlusion or
touching coins, and does not replace the production detector. The CI run stores
the JSON report as the `project-04-oblique-geometry-report` artifact.

### Why the two differ

The same code reaches 98.3% denomination accuracy on controlled geometry and
19.3% on the public photos. The sub-pixel measurement added in this revision moved
the controlled number from 87.5% to 98.3% (unassigned 5.8% to 0.8%) and the public
number from 20.5% to 19.3%, which is one coin out of 83 and inside the noise of a
13-image set. That null result is the useful finding: on real photos the radius is
not the limiting factor, the scale is. The measured reasons:

- **The coins are seen at an angle.** The median aspect ratio of the annotated
  boxes, after undoing the flip augmentation, is 0.76: one axis of each coin is
  about 24% shorter than the other. A circle fitted to an ellipse has no single
  correct radius.
- **The measured radius is therefore noisy.** Under the fitted scale, 77% of
  matched coins have a diameter error above 1 mm, 43% above 2 mm and 25% above
  4 mm.
- **The classes are only 2 mm apart.** A 2 mm error is a whole denomination.
- **The annotations are biased.** The boxes are consistently smaller than the
  coins, which is what the +3 mm bias of the box-scale protocol measures. Part of
  the apparent error is the reference, not the detector.

A diameter-only method needs fronto-parallel coins, a scale reference and a
detector whose radius is accurate to well under 1 mm. The Hough stage here is not
that accurate on hand-held photos, which is why the project reports it rather
than tuning the tolerance until the number looks better.

### Reproduce

```bash
python scripts/fetch_data.py
python scripts/tune_params.py                       # parameter sweep, train split
python scripts/evaluate_public.py --split valid --split test \
    --param2 35 --min-dist 110 --blur 5 --dp 1.5 --min-radius 35 --max-radius 110
python scripts/evaluate_synthetic.py --scenes 20
```

Outputs are written to `docs/results/`: `metrics_public.json`,
`metrics_public_baseline.json`, `metrics_synthetic.json`, `param_sweep.json` and
three annotated synthetic example scenes.

The six annotated public examples are not committed. They are drawn on the Kaggle
photos, which are downloaded rather than redistributed here, so
`evaluate_public.py` writes them to `docs/results/` on your machine when you run
it against the fetched dataset. The committed metric files name the same images
and are reproducible from the commands above.

## Does appearance carry information the diameter misses?

Measured 23 December 2026. On the public photographs the diameter alone reaches 17 to 24 %
label accuracy, because the diameter error is about 3 mm against denomination gaps of 1 to
2 mm. The coins are distinguishable by eye: nickel-plated 25 piastres, brass-plated
50 piastres and the bimetallic 1 pound have different faces.

`scripts/analyse_appearance.py` adds one cheap feature, the mean saturation inside the coin
face, and compares three things:

| Comparison | Test split (25 coins) | Leave-one-out (83 coins) |
|---|---|---|
| Nearest nominal diameter (the shipped assignment) | 0.4400 | 0.4940 |
| Nearest centroid on diameter and saturation | 0.6800 | 0.6145 |
| Saturation alone | 0.6400 | not computed |

The feature carries real signal: leave-one-out over every matched coin rises from 0.4940 to
0.6145. It is also a small sample. The 99 images are 42 source photographs augmented three
times, 83 coins survive matching, and the test split is 25 coins, so every difference in
that table is a handful of coins.

**No change to the shipped assignment follows from this.** The analysis is committed, with
its numbers, so that a future change can be measured against it on more data instead of
being asserted. Records: `docs/results/appearance_analysis.json`.

## Tests

```bash
pytest -q
```

The suite covers circle detection on synthetic coins of known radius, nearest
denomination assignment including the tolerance boundary, empty images, images
with no circles, invalid and missing configuration, unreadable input, and the
command line. It does not need the downloaded datasets: every image is built in
the test.

## Layout

```
src/main.py                  entry point
src/coin_counter/detection.py    grey conversion, blur, Hough circles
src/coin_counter/calibration.py  pixel-to-millimetre scale
src/coin_counter/assignment.py   diameter to denomination
src/coin_counter/counter.py      pipeline, totals, annotation
src/coin_counter/config.py       configuration loading and validation
src/coin_counter/cli.py          command line
data/coin_sizes.json         denomination table (committed)
data/raw/                    downloaded datasets (git-ignored)
scripts/                     data fetch, evaluation, synthetic renderer
tests/                       pytest suite
docs/                        methodology, dataset notes, results
```

## Limitations

- **Diameter alone cannot separate similar-sized denominations.** The 2005 brass
  50 piastre coin and the 1 pound coin are both 25 mm; no diameter method can
  tell them apart. The 5, 10, 25 and 50 piastre and 1 pound types are 1-2 mm
  apart, which is within the measurement error measured above.
- **Coin photographs vary in lighting and wear.** Specular highlights, shadows,
  tarnish and worn rims move the edge that the Hough transform locks onto. The
  measured radius error on hand-held photos is far larger than the class spacing.
- **Oblique photographs.** Coins seen at an angle are ellipses. A circle fit
  cannot recover the true diameter without rectifying the image first.
- **Calibration.** The scale must come from a reference object in the same plane
  as the coins, or from a fixed camera setup. A reference object at a different
  height gives a wrong scale for every coin.
- **Overlapping coins.** Coins that overlap hide part of their edge; the Hough
  stage may merge or miss them.
- **Colour and texture are not used.** The stretch goal, using colour or texture
  to separate similar-sized denominations, is not implemented. A bimetallic
  check would separate the 1 pound coin from the 2005 50 piastre coin.

## Responsible use

Coin photographs are not personal data, but use images you have the right to use.
Do not use this project for banknote counting, vending machines, or any purpose
where a wrong total matters: the measured accuracy above is not sufficient for
that. It is an educational classical-vision project, not a counting instrument.

## Future improvements

- The appearance analysis shows saturation carries signal (leave-one-out 0.494 to 0.615) but the
  public set is too small to justify shipping it; a larger photographed set is the next step.
- Scale recovery without a reference object, which the public photographs do not provide.
- Overlapping-coin separation, which the current circle fit handles poorly.

## References

- Egyptian coin specifications: Numista catalogue entries recorded in `data/coin_sizes.json`
- Dataset sources and licences: `docs/dataset_sources.md`
- Synthetic and public benchmark records: `docs/results/`

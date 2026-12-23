# 09. Pilgrim ID & Luggage-Tag Rectifier

Detects an ID card or luggage tag in a photograph, rectifies it to a canonical
aspect ratio, corrects uneven outdoor lighting, and optionally reads its text.

## Pipeline

## Overview

Rectifies a photographed ID card or luggage tag into a flat, evenly lit image, so that the
text on it can be read or matched.

## Problem statement

Tags are photographed at an angle, in poor light and often on a curved surface. The
rectification step has to find four corners that are not always visible as lines, and the
illumination correction has to remove a gradient without erasing print.

## Objectives

- Rectify the tag from its four corners.
- Correct illumination without destroying text contrast.
- Measure corner accuracy on synthetic scenes and rectification quality on real photographs.
- Be explicit that the real photographs are receipts, an openly licensed proxy.

## Algorithms

Corner detection and ordering, four-point perspective correction, and illumination correction
by background estimation and division. Evaluation compares rectified geometry against synthetic
ground truth and measures text-line alignment on real receipts.

## System architecture

`src/` holds corner detection, rectification, illumination correction and the CLI. `scripts/`
holds the synthetic benchmark, the CORD fetch and the real rectification evaluation.

1. **Four-corner detection** — candidate quadrilaterals from luminance edges,
   per-channel colour edges, Otsu regions and the complement of the
   border-connected surface; filtered on area, convexity, aspect, fill ratio,
   contrast and boundary strength; ranked by a shape/contrast/detail score; the
   winner's sides are then snapped to the local gradient ridges and refitted as
   lines to give sub-pixel corners. A manual-corner mode bypasses detection.
2. **Perspective rectification** — homography to a canonical ID-1 aspect ratio
   (85.6 / 53.98), with the output width taken from the measured card width.
3. **White balance** — a selectable estimator: gray-world, white-patch (with
   saturated specular pixels excluded) or shades-of-gray (Minkowski p-norm,
   p = 6). Default: shades-of-gray.
4. **Illumination flattening** — divides out the slow-varying luminance field
   (shadows, vignetting, glare falloff) while keeping the exposure.
5. **Local contrast** — CLAHE on the L channel of LAB.
6. **Optional OCR** — Tesseract through `pytesseract`, only if an engine is
   installed; the stage is skipped otherwise and the CLI says why.

The order matters: white balance and flattening need the card's own pixels, so
they run after the warp; CLAHE runs last because it amplifies whatever noise
and cast are still present.

## Results

Two benchmarks are reported. The first is synthetic: 120 rendered scenes of
1000x760 px, cards rendered at 640 px wide, randomised colour casts,
directional and blob shadows, specular highlights, vignetting, optional
defocus, perspective, in-plane rotation and sensor noise. The second is real:
370 annotated lines from 40 photographed receipts in CORD v2 (see
[Real photographs](#real-photographs-cord-v2)).

Seed `20261220`. Reproduce with:

```bash
python scripts/benchmark.py --cases 120 --seed 20261220 --out docs/results
```

Full output, including the per-case records, is in `docs/results/benchmark.md`
and `docs/results/benchmark.json`; example inputs, rectified cards and enhanced
cards are in `docs/results/`.

### Rectification

| Metric | Value |
|---|---|
| Cases | 120 |
| Detection failures | 0 |
| Detection rate | 100.0% |
| Rectification success rate (mean corner error <= 5 px) | 95.8% |
| Cases within 2 px | 109 (90.8%) |
| Cases within 5 px | 115 (95.8%) |
| Cases within 10 px | 118 (98.3%) |
| Mean corner error | 1.74 px |
| Median corner error | 1.25 px |
| 90th percentile corner error | 1.98 px |
| Worst corner error | 15.09 px |

### Enhancement (ground-truth label region)

Baseline is the rectified, unenhanced card: RMS contrast 41.75, entropy 5.837
bits, Michelson contrast 0.648, residual paper cast 0.244.

| Configuration | RMS contrast | Δ RMS | Entropy (bits) | Δ entropy | Michelson | Δ Michelson | Paper cast | Δ cast |
|---|---|---|---|---|---|---|---|---|
| rectified only | 41.75 | +0.00 | 5.837 | +0.000 | 0.648 | +0.000 | 0.244 | +0.000 |
| gray-world | 41.97 | +0.22 | 5.828 | -0.010 | 0.651 | +0.002 | 0.063 | -0.181 |
| white-patch | 46.09 | +4.34 | 5.871 | +0.034 | 0.649 | +0.000 | 0.028 | -0.216 |
| shades-of-gray | 41.59 | -0.15 | 5.824 | -0.013 | 0.651 | +0.002 | 0.017 | -0.227 |
| flatten only | 40.18 | -1.56 | 6.151 | +0.313 | 0.650 | +0.002 | 0.248 | +0.004 |
| CLAHE only | 46.41 | +4.66 | 6.475 | +0.638 | 0.676 | +0.027 | 0.226 | -0.019 |
| gray-world + flatten | 40.44 | -1.31 | 6.181 | +0.344 | 0.653 | +0.005 | 0.062 | -0.182 |
| white-patch + flatten | 44.37 | +2.62 | 6.262 | +0.424 | 0.651 | +0.002 | 0.031 | -0.214 |
| shades-of-gray + flatten | 40.07 | -1.67 | 6.166 | +0.329 | 0.653 | +0.005 | 0.019 | -0.225 |
| gray-world + flatten + CLAHE | 45.79 | +4.05 | 6.706 | +0.868 | 0.682 | +0.033 | 0.058 | -0.186 |
| white-patch + flatten + CLAHE | 48.50 | +6.75 | 6.704 | +0.867 | 0.680 | +0.032 | 0.029 | -0.215 |
| **shades-of-gray + flatten + CLAHE** (default) | **45.53** | **+3.78** | **6.701** | **+0.864** | **0.681** | **+0.033** | **0.018** | **-0.226** |

Why shades-of-gray is the default: it removes 92.6% of the measured paper cast
(0.244 to 0.018), the most of the three estimators. Gray-world assumes the
average scene is neutral, and a card with a coloured header band, a grey photo
box and dark print is not, which leaves 0.063 of the cast behind. White-patch
reaches 0.029 but depends on a true white point being present and unsaturated;
specular highlights and clipped paper bias it, so it is offered but not
defaulted to.

### Text recognition

Tesseract 4.1.1 (`eng`, `--psm 6`), evaluated on the ground-truth label region
of the rectified card so the measurement isolates enhancement from layout
error. Reference text is the label printed on the synthetic card.

| Stage | Mean CER | Median CER | 90th percentile | Exact matches |
|---|---|---|---|---|
| Rectified, unenhanced | 0.0197 | 0.0000 | 0.0291 | 90 / 120 |
| After default enhancement | 0.0273 | 0.0227 | 0.0526 | 58 / 120 |

An auxiliary comparison over 60 cases of the same seed isolates the stages:

| Stage | Mean CER | Exact matches |
|---|---|---|
| Rectified, unenhanced | 0.0182 | 49 / 60 |
| shades-of-gray + flatten (no CLAHE) | 0.0126 | 44 / 60 |
| shades-of-gray + flatten + CLAHE (default) | 0.0239 | 30 / 60 |
| gray-world + flatten + CLAHE | 0.0253 | 33 / 60 |

White balance plus flattening reduces the character error rate by about 31%
relative to the unenhanced rectified card. CLAHE does not help text
recognition here: it raises contrast and entropy but also amplifies sensor
noise in the flat paper, which costs about 0.011 CER. It is kept in the
default because the project's enhancement objective is the measured contrast
and entropy gain, and it is exposed as `--no-clahe` for OCR-oriented use, where
that variant is the more accurate one. No OCR-specific stage was added.

### Real photographs: CORD v2

The synthetic benchmark above has known corners and known text, which is what
makes corner error measurable, but it is not a photograph. This section adds a
real-data evaluation on **CORD v2**: 1,000 real photographed receipts with
four-point quadrilateral annotations for every line and word.

- **Dataset:** https://huggingface.co/datasets/naver-clova-ix/cord-v2
- **Licence:** CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- **Attribution:** CORD v2 (Consolidated Receipt Dataset for Post-OCR Parsing) by
  Seunghyun Park, Seung Shin, Bado Lee, Junyeop Lee, Jaeheung Surh, Minjoon Seo
  and Hwalsuk Lee, NeurIPS 2019 Workshop on Document Intelligence, licensed
  CC BY 4.0.

**What these images are.** CORD v2 is photographed **receipts**, not store price
tags. A receipt line is the same geometric problem as a printed tag - a
perspective-distorted rectangle that has to be flattened before it can be read -
but the material, the lighting and the layout are different, and none of the
numbers below are a claim about price tags.

**How it is measured.** A bounded subset of 40 receipts (370 lines) is used,
filtered to lines at least 10 px high whose annotated text has at least three
characters. Each line's quad is the ground truth: the project's own homography
(`rectification.warp_to_canonical`) warps it, and two things are measured.

*Geometry.* The skew of a line is the angle of the best-fit line through its word
centres. After the warp the same word centres are measured again, so the residual
tilt is direct evidence of what the homography did, with no invented ground
truth beyond the annotation the dataset already provides.

| measure | before | after |
| ------- | ------ | ----- |
| mean absolute tilt | 1.415 deg | 0.267 deg |
| median absolute tilt | 0.90 deg | 0.06 deg |
| 90th percentile | 3.59 deg | 0.53 deg |
| share of lines within 1 deg | 0.53 | 0.97 |

277 of 370 lines improved, 8 got worse, mean reduction 1.148 deg.

*Text.* Tesseract 4.1.1 (`eng`, `--psm 7`) reads the same line in three states,
scored as character error rate against the annotated line text after
normalisation (upper case, punctuation removed).

| state | mean CER | median CER | 90th percentile | exact matches |
|---|---|---|---|---|
| raw axis-aligned crop | 0.1493 | 0.0000 | 0.5294 | 223 / 370 |
| rectified | **0.1281** | 0.0000 | 0.4167 | 224 / 370 |
| rectified + default enhancement | 0.1518 | 0.0000 | 0.5000 | 210 / 370 |

Rectification improves real OCR by about 14% relative (0.1493 to 0.1281) and the
default enhancement chain makes it worse (0.1518), which is the same direction
the synthetic benchmark measured: CLAHE buys contrast and costs character
accuracy. Nothing here was tuned on these receipts; the settings are the ones the
synthetic benchmark chose.

![Receipt with annotated line quads](docs/results/cord_real/receipt_000_quads.jpg)
![Rectified receipt lines](docs/results/cord_real/receipt_000_rectified_lines.jpg)

Full output, including per-line records with every raw and recognised string, is
in `docs/results/cord_real.json` and `docs/results/cord_real.md`; the subset
manifest and dataset summary are in `docs/results/cord_dataset_summary.json`.
Reproduce with:

```bash
python scripts/fetch_cord.py --receipts 40
python scripts/evaluate_real_rectification.py --receipts 40 --max-lines 400
```

The receipt images are not committed; `data/input/` is ignored. What this
evaluation does **not** cover: corner detection on receipts (the annotated quad
is used as input, so the detector is not exercised here), identity-document
imagery of any kind, or a price-tag dataset, which does not exist publicly with
this kind of annotation.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/main.py path/to/photo.jpg
python src/main.py path/to/photo.jpg -o out/enhanced.jpg --rectified-output out/rectified.jpg
python src/main.py path/to/photo.jpg --corners "120,80;900,100;880,600;100,580"
python src/main.py path/to/photo.jpg --ocr --debug-dir out/debug
python src/main.py path/to/photo.jpg --white-balance white_patch --no-flatten
```

The default output path is `data/output/<name>_enhanced.jpg`. The CLI exits
with status 2 and an `error:` line when the input cannot be read or no card is
The real evaluation has two halves. The geometry half (line tilt before and after
rectification) runs with the base requirements. The OCR half needs the optional engine as well:

```bash
pip install pytesseract        # plus the Tesseract system binary
```

Verified on a clean environment on 23 December 2026: fetch 40 receipts and 459 annotated lines,
evaluate 370 lines, mean absolute tilt 1.415 deg before and 0.267 deg after, share within 1 deg
0.53 to 0.97, character error rate 0.1493 raw and 0.1281 rectified, which reproduces the numbers
reported below.

found. Text recognition is optional: `pytesseract` is an optional dependency
and the OCR stage is skipped, with a message, when no engine is installed.

## Layout

```
src/main.py              command-line entry point
src/tagrect/geometry.py  corner ordering, side lengths, canonical output size
src/tagrect/detection.py candidate generation, scoring, gradient snapping
src/tagrect/rectification.py  perspective warp to the canonical aspect
src/tagrect/illumination.py   white balance, flattening, CLAHE
src/tagrect/ocr.py       optional Tesseract hook
src/tagrect/pipeline.py  end-to-end processing of one image
src/tagrect/synthetic.py seeded tag renderer used by the benchmark and tests
src/tagrect/cli.py       argument parsing and reporting
scripts/benchmark.py     reproducible benchmark and report writer
scripts/cord.py          CORD v2 constants, licence, line quads and CER helpers
scripts/fetch_cord.py    downloads the bounded CORD v2 subset and dataset summary
scripts/evaluate_real_rectification.py  real-data geometry and OCR evaluation
tests/                   pytest suite (no external image files needed)
docs/methodology.md      method notes and experiment log
docs/results/            benchmark report, records, CORD evaluation and figures
```

## Tests

```bash
python -m pytest tests -q
```

68 tests: corner ordering and geometry, detection on a rendered card,
rectification geometry, white-balance and flattening behaviour on a known cast,
the OCR hook, input validation (missing file, non-image file, directory),
behaviour when no card is detectable, the CORD helpers (line quads from word
quads, text normalisation, character error rate, tilt from word centres), and the
CLI including its exit codes.

Three of them exercise the OCR stage and run only when Tesseract and
`pytesseract` are both present; with the engine installed all 68 run.

## What is synthetic and what is real

The synthetic benchmark's numbers come from images rendered by
`src/tagrect/synthetic.py`. No real identity document or tag photograph was used
there, in the benchmark or in the tests: that imagery is sensitive and cannot be
published. The generator draws invented names, serial numbers and group labels,
and the degradations are modelled (colour gains, gradient and blob shadows,
Gaussian specular blobs, radial vignetting, defocus, noise) rather than sampled
from a camera response. Absolute corner errors and character error rates from
that benchmark therefore describe the generator, not a specific phone or dataset.

The CORD v2 evaluation in [Real photographs](#real-photographs-cord-v2) is real
imagery under real lighting, but it measures the rectification and enhancement
stages against annotated line quads, not corner detection, and it is receipts
rather than price tags. Neither benchmark covers the other's gap, which is why
both are reported.

## Limitations

- Detection is calibrated on cards that lie inside the frame with a visible
  border. A tag that runs off the edge, or sits on a surface with the same
  colour and brightness, will fail or be under-estimated; the failure is
  reported rather than guessed at.
- A single quadrilateral is assumed. A bent, curled or partly occluded card
  needs a deformable model.
- The canonical aspect is a prior (ID-1 by default). Cards of another shape
  need `--aspect`, or `--aspect auto`, which is less accurate under
  perspective.
- The illumination model is a smooth field. A hard shadow edge crossing the
  text, or a saturated highlight over a digit, is not recovered.
- The benchmark's degradation parameters are bounded: severity 1.0 is harsh but
  not extreme (no motion blur, no rolling-shutter artefacts, no JPEG
  re-compression chains).
- The measured worst case (15.09 px) comes from a scene where the coloured
  header band has almost no contrast against the surface; a user-visible
  reminder to check the overlay is preferable to trusting the corner silently.
- No security or privacy filtering is applied to input images. Do not process
  identity documents you are not authorised to handle.

## Responsible use

Use consented, appropriately licensed data. Do not upload private identity
documents, and do not treat this tool as an identity-verification system: it
rectifies geometry and light, it does not authenticate anything.

## Future improvements

- The real benchmark uses CORD v2 receipts because no openly licensed ID or luggage tag
  dataset was found; that proxy should be stated wherever the numbers are quoted.
- Curved surfaces (a tag on a bag) are not modelled by a single homography.
- Low-light photographs with motion blur remain the weakest case.

## References

- CORD v2: https://huggingface.co/datasets/naver-clova-ix/cord-v2
- Dataset sources and licence position: `docs/dataset_sources.md`
- Benchmark records: `docs/results/benchmark.md`

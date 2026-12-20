# 11. Build-Your-Own-ISP Demo

A minimal camera image-signal-processing (ISP) pipeline written from first
principles in Python, with a synthetic scene that has a known ground truth so
the quality of every stage can be measured instead of judged by eye.

The pipeline covers Bayer synthesis, black-level correction, demosaicing (three
implementations plus a nearest-neighbour floor), white balance (three
estimators), colour correction, gamma encoding and optional sharpening. Each
stage is a separate function, the pipeline records every intermediate array,
and a terminal walkthrough shows what each step does to the image.

## Pipeline

| Stage | Function | What it does |
|---|---|---|
| Bayer synthesis | `cfa.mosaic` | Samples an RGB scene through a 2x2 CFA (`RGGB`, `BGGR`, `GRBG`, `GBRG`). |
| Black level | `stages.apply_black_level` | Removes the sensor pedestal and normalises to 0..1. |
| Demosaic | `stages.demosaic` | Reconstructs the two missing colours per photosite (`nearest`, `bilinear`, `opencv`, `malvar`). |
| White balance | `stages.white_balance` | Per-channel gains from `gray_world`, `white_patch` or `shades_of_gray`; anchored on green. |
| Colour correction | `stages.apply_color_correction` | 3x3 matrix from sensor colour to the target primaries; identity by default, `fit_color_correction` fits one by least squares. |
| Gamma | `stages.apply_gamma` | Power-law display encoding (default exponent 1/2.2). |
| Sharpening | `stages.unsharp_mask` | Optional unsharp mask, off by default (see the results). |

## Layout

```
src/cfa.py           Bayer pattern geometry, mosaicking, site masks
src/stages.py        every stage as an independent function
src/pipeline.py      ISPConfig, run_pipeline, per-stage records
src/metrics.py       PSNR, SSIM, Delta-E 76, MAE, RMS contrast
src/synth.py         synthetic scene generator and illuminant cast
src/figures.py       stage sheet, white-balance comparison, gamma figure
src/stepthrough.py   terminal stage-by-stage walkthrough
src/evaluate.py      the measurement run behind docs/results
src/cli.py           command-line interface
src/main.py          compatibility entry point for cli.py
tests/               pytest suite (no external files required)
docs/results/        measured numbers and figures produced by evaluate
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

All commands run from this project directory.

```bash
# 1. Pipeline on a single-channel Bayer dump (8- or 16-bit PNG/TIFF)
python src/cli.py run --input data/input/raw.tiff --pattern BGGR -o data/output/isp.png

# 2. Pipeline on an ordinary colour photo: it is mosaicked with the chosen
#    pattern first, so the whole pipeline can be demonstrated without RAW data
python src/cli.py run --input data/input/photo.jpg --pattern RGGB -o data/output/isp.png

# 3. Synthetic scene, its mosaic, and the pipeline output
python src/cli.py synthetic --out-dir data/output

# 4. Stage-by-stage walkthrough in the terminal (no browser, no GUI needed)
python src/cli.py step --synthetic --out-dir data/output/stages

# 5. Stage sheet as one figure
python src/cli.py sheet --synthetic -o docs/results/stage_sheet.png

# 6. Full measurement run
python src/cli.py evaluate --out docs/results --seed 7
```

`run`, `sheet` and `step` accept `--pattern`, `--demosaic`, `--wb`, `--gamma`,
`--black-level`, `--white-level` and `--sharpen`. Run
`python src/cli.py <command> --help` for the full list.

### The step-through demo

No UI library is installed in this environment (no Streamlit, Gradio or
Tkinter), so the walkthrough is a terminal program: it prints each stage with
its shape, value range and channel means, writes the stage image to
`data/output/stages/`, and waits for Enter between stages (`--no-wait` runs it
unattended). Stages before the gamma stage hold linear light and are
display-encoded only for viewing; the printed numbers always describe the
actual stage output. The stage sheet written by `sheet`/`evaluate` is the
visual companion for reports and reviews.

## Results

All numbers below were produced by

```bash
python src/cli.py evaluate --out docs/results --seed 7
```

on a 320x240 synthetic scene (Python 3.10.12, numpy 2.2.6, OpenCV 5.1.0). The
full tables, including all four CFA layouts, are in
[`docs/results/metrics.md`](docs/results/metrics.md) and the raw values in
[`docs/results/metrics.json`](docs/results/metrics.json). Nothing in this
section is an estimate.

### Demosaicing (RGGB, full frame)

| Method | PSNR (dB) | SSIM | Delta-E 76 | MAE (levels) | Time (ms) |
|---|---|---|---|---|---|
| nearest | 18.89 | 0.8595 | 7.23 | 5.55 | 3.6 |
| bilinear (numpy) | 20.90 | 0.9127 | 6.53 | 5.99 | 0.7 |
| opencv (bilinear) | 20.90 | 0.9127 | 6.54 | 5.99 | 0.4 |
| malvar | 22.79 | 0.8648 | 6.03 | 5.90 | 1.1 |

The four CFA layouts give the same numbers to within 0.15 dB, as expected for a
scene that has no preferred orientation; the full table is in `metrics.md`.
The OpenCV row reproduces the numpy bilinear row: they agree to 70.8 dB, recorded
as `demosaic.bilinear_vs_opencv_psnr_db` in `metrics.json`. That agreement
cross-checks the hand-written interpolation and the pattern-to-code mapping.

Malvar-He-Cutler wins on PSNR by 1.89 dB over bilinear and lowers the mean
Delta-E from 6.53 to 6.03, but loses 0.048 SSIM. The region breakdown shows
why:

| Method | Region | PSNR (dB) | SSIM |
|---|---|---|---|
| bilinear | smooth (patch grid) | 26.94 | 0.9278 |
| malvar | smooth (patch grid) | 24.45 | 0.8409 |
| bilinear | fine detail (line pairs) | 18.27 | 0.9014 |
| malvar | fine detail (line pairs) | 21.47 | 0.8892 |

Gradient-corrected interpolation is 3.20 dB better where the scene has detail
near the sampling limit and 2.49 dB worse on flat patches. On flat areas the
correction term is driven by the difference between the red plane's curvature
and the green plane's, which in this scene is dominated by the per-pixel
dither: bilinear smooths that noise, Malvar amplifies it. Both effects are
real and are why the demo keeps both implementations available.

### White balance under a known cast

The scene is multiplied by an illuminant of RGB (0.55, 1.00, 1.35), mosaicked,
demosaiced with Malvar, then corrected. Colour error is measured after removing
one global exposure factor, so the table compares colour, not brightness.

| Estimator | Gains (R, G, B) | PSNR (dB) | SSIM | Delta-E 76 | MAE (levels) |
|---|---|---|---|---|---|
| none (cast) | 1.000, 1.000, 1.000 | 15.77 | 0.7977 | 27.79 | 26.36 |
| gray world | 1.482, 1.000, 0.540 | 19.40 | 0.8334 | 21.04 | 15.92 |
| white patch (99th percentile) | 1.505, 1.000, 0.984 | 19.14 | 0.8383 | 19.88 | 18.48 |
| shades of gray (p = 6) | 1.605, 1.000, 0.787 | 21.50 | 0.8472 | 10.71 | 11.30 |
| oracle: true illuminant | 1.818, 1.000, 0.741 | 21.51 | 0.8457 | 9.21 | 9.21 |

Shades of gray wins: 10.33 Delta-E below gray world, 9.17 below white patch,
and 1.50 above the upper bound set by correcting with the true illuminant.
Gray world fails here for the expected reason: this scene is not average-gray,
so a mean-based estimate over-corrects red and under-corrects blue. The oracle
row is a reference, not an estimator.

### Gamma exponent

| Exponent | Gamma value | RMS contrast | Contrast change | Mean luminance |
|---|---|---|---|---|
| 1.000 | 1.00 | 0.2122 | 0.0% | 0.3189 |
| 0.556 | 1.80 | 0.1921 | -9.5% | 0.4780 |
| 0.455 | 2.20 | 0.1810 | -14.7% | 0.5345 |
| 0.357 | 2.80 | 0.1662 | -21.7% | 0.6001 |

Gamma is an encoding step, not a quality gain: it raises mean luminance from
0.319 to 0.535 at 1/2.2 while reducing measured RMS contrast by 14.7%. The
figure `docs/results/gamma_contrast.png` shows both curves and a crop at each
exponent.

### Colour correction

| Condition | MAE (levels) | Delta-E 76 |
|---|---|---|
| before correction, full frame | 9.35 | 9.84 |
| fitted on the same pixels | 6.53 | 6.30 |
| before correction, bottom half only | 7.99 | 8.35 |
| fitted on the top half, evaluated on the bottom half | 7.28 | 7.04 |

The held-out rows are the honest ones: fitting a 3x3 matrix on the top half of
the scene and applying it to the bottom half lowers Delta-E on that half from
8.35 to 7.04 (16%), so the gain is not only an artefact of fitting on the same
pixels. A real camera would fit this
matrix from measured patches under a controlled illuminant; this demo fits it
from the synthetic ground truth, which is a weaker test.

### Sharpening

| Unsharp amount | PSNR (dB) | SSIM | RMS contrast |
|---|---|---|---|
| 0.0 (off) | 22.69 | 0.8490 | 0.1810 |
| 0.4 | 22.15 | 0.8256 | 0.1903 |
| 0.6 | 21.75 | 0.8112 | 0.1939 |
| 1.0 | 20.96 | 0.7804 | 0.1987 |

Sharpening raises measured contrast (0.181 to 0.199) and lowers PSNR by 1.73 dB
and SSIM by 0.069. On a full-reference reconstruction it does not help, so the
stage is implemented but disabled by default (`--sharpen 0`). It is kept
because the brief asks for it and because a perceptual metric might rank it
differently; this demo does not measure perception.

### Stage timing (320x240, best of three)

| Stage | Time (ms) |
|---|---|
| black level | 0.04 |
| demosaic (malvar) | 1.03 |
| white balance (shades of gray) | 1.53 |
| colour correction (identity) | 0.19 |
| gamma | 0.29 |
| sharpen (unsharp mask) | 0.32 |
| full pipeline, default config | 3.17 |

## What is synthetic

Every number above comes from a generated scene, not from a camera:

- The scene is built in `src/synth.py` from a hue/saturation patch grid, 1-4 px
  black/white line pairs, a saturated diagonal edge, three discs, a smooth
  illumination ramp and a fixed-seed dither of standard deviation 0.004
  (about one 8-bit level).
- Its values are treated as linear scene radiance in 0..1.
- The Bayer mosaic is produced by sampling that scene, so the ground truth is
  exact by construction: there is no lens, no sensor, no noise model beyond the
  dither, and no demosaicing-independent reference other than the same scene.
- The illuminant cast, the colour-correction fit and the oracle row all use the
  known synthetic values, which a real camera does not have.

Consequently the absolute PSNR and Delta-E values are only meaningful relative
to each other on this scene. They are not a claim about performance on real
RAW files, and the fine-detail region is deliberately harsher than a typical
photograph.

## Tests

```bash
python -m pytest -q
```

113 tests, all passing, no external files or network access required. They
cover the CFA round trip on a known image, the pattern-to-OpenCV code mapping,
each stage in isolation, the pipeline output range and dtype, rejection of an
unknown pattern, an odd-sized mosaic and an unreadable input file, and the
metrics themselves (identical images give infinite PSNR and SSIM 1).

## Limitations

This demo models a small part of a real ISP. It does **not** model:

- lens shading or vignetting correction, dead-pixel correction, or any
  calibration of the sensor;
- noise reduction, or the noise amplification that gradient-corrected
  demosaicing causes (visible in the flat-patch result above);
- a colour-correction matrix derived from measured sensor responses, or any
  white-balance method that estimates a spatially varying illuminant;
- auto-exposure, tone mapping, or the sRGB piecewise transfer curve (a single
  power law is used instead);
- chromatic aberration, rolling shutter, or any lens distortion;
- 10/12/14-bit RAW containers: input is an 8- or 16-bit PNG/TIFF, so the bit
  depth and black level of a real sensor are approximated by CLI flags;
- JPEG or display-pipeline comparison, which the original brief listed as a
  stretch goal.

The demosaic comparison is full-reference and synthetic; on real data the
ranking between bilinear and Malvar depends on scene content and noise level,
as the region breakdown already shows.

## Responsible use

The project ships only synthetic data, so no consent or licensing issue arises
from the committed images. If you add your own photographs, use images you have
the right to use, and do not commit private documents or identifiable faces.

## References

- H. S. Malvar, L. He, R. Cutler, "High-quality linear interpolation for
  demosaicing of Bayer-patterned color images", ICASSP 2004.
- G. Buchsbaum, "A spatial processor model for object colour perception",
  Journal of the Franklin Institute, 1980.
- G. D. Finlayson, E. Trezzi, "Shades of gray and colour constancy", IS&T/SID
  Color Imaging Conference, 2004.

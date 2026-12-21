# Methodology — Build-Your-Own-ISP Demo

## 1. Input definition

The sensor model is a single-channel 2x2 colour-filter array. A layout is named
by its top-left tile in row-major order: `RGGB`, `BGGR`, `GRBG`, `GBRG`. Green
occupies half the photosites, red and blue a quarter each, so a mosaic is a
quarter-resolution sample of red and blue and a half-resolution sample of green.

Inputs are 8- or 16-bit PNG/TIFF files. The sensor scale is taken from the
stored bit depth (255 or 65535) and can be overridden with `--white-level`; the
black pedestal is `--black-level`. A colour image given as input is treated as a
scene and mosaicked with the requested pattern, which makes the whole pipeline
runnable without a RAW file.

Image dimensions must be even: a 2x2 CFA has no defined phase on an odd grid.
The pipeline rejects odd sizes with an explicit error rather than silently
cropping, so a caller always knows what was processed.

## 2. Why the ground truth is synthetic

Demosaic, white balance and gamma can only be scored against a known true
colour image. No public RAW file ships with its exact ground truth, and a
camera JPEG is already the output of an unknown ISP, so it cannot serve as a
reference for a stage-by-stage comparison.

The scene in `src/synth.py` is therefore generated procedurally and used as the
reference:

- a 6x4 grid of hue/saturation patches (uniform areas for colour accuracy);
- 1, 2, 3 and 4 px black/white line pairs (detail at and beyond the sampling
  limit, where demosaic methods separate);
- a hard saturated diagonal edge and three discs (chroma bleeding on edges);
- a smooth illumination ramp (large-scale gradient);
- a fixed-seed dither with standard deviation 0.004, about one 8-bit level, so
  flat areas are not perfectly uniform.

The values are treated as linear scene radiance in 0..1. The mosaic is produced
by sampling that array, so the ground truth is exact by construction. Every
random draw uses `numpy.random.default_rng(seed)` with `seed = 7`, which is
recorded in `docs/results/metrics.json`.

## 3. Stage design

| Stage | Implementation choice | Reason |
|---|---|---|
| Black level | `(raw - black) / (white - black)`, clipped to 0..1 | Removes the pedestal before any interpolation; interpolation of a biased signal biases every later stage. |
| Demosaic | nearest, bilinear (normalised convolution), OpenCV bilinear, Malvar-He-Cutler | One crude floor, one linear baseline, one cross-check, one gradient-corrected method. |
| White balance | gray world, white patch (99th percentile), shades of gray (p = 6) | Three estimators of increasing robustness to non-average scenes; gains anchored on green so the stage changes colour, not exposure. |
| Colour correction | 3x3 matrix, identity by default, least squares fit available | Keeps the stage present and inspectable without pretending a synthetic scene needs a sensor matrix. |
| Gamma | power law, default exponent 1/2.2 | Display encoding; reported as a contrast change, never as a quality gain. |
| Sharpening | unsharp mask, disabled by default | Kept because the brief asks for it; measured to reduce PSNR and SSIM, so it is off unless requested. |

Bilinear is implemented as normalised convolution with a 3x3 kernel per
channel, which makes the "keep the measured sample, average the missing one"
behaviour explicit and works unchanged for all four layouts. Malvar-He-Cutler
uses the five published 5x5 filters divided by 8 and selects, per photosite,
which of them applies by comparing the channel measured to the east of each
pixel with the target channel.

## 4. Metrics

- **PSNR** on the 0..255 scale, `10 log10(255^2 / MSE)`, infinite for identical
  images.
- **SSIM**: Gaussian window 11x11 with sigma 1.5, K1 = 0.01, K2 = 0.03, mean of
  the three per-channel maps.
- **Delta-E 76**: mean Euclidean distance in CIELAB, with sRGB values scaled to
  0..1 before conversion.
- **MAE**: mean absolute error over all pixels and channels, in 8-bit levels.
- **RMS contrast**: standard deviation of Rec. 709 luminance in 0..1.
- **Exposure alignment** (white-balance table only): one global scale
  `sum(image * reference) / sum(image^2)` applied before scoring, because every
  white-balance estimator changes brightness as well as colour. The scale is
  reported in `metrics.json` so nothing is hidden.

## 5. Comparison protocol

One scene, one seed, one command:

```bash
python src/cli.py evaluate --out docs/results --seed 7
```

The only things that vary between rows are the method under test; the pattern,
the scene, the illuminant and the pipeline order are fixed. Timing is the best
of three runs on the same machine and is reported as an indication, not as a
benchmark. Nothing is averaged over multiple scenes, so a difference of a few
hundredths of a dB should not be read as significant; the differences reported
in the README are 0.5 dB and larger.

## 6. Experiment log

| Run | Configuration | Metric | Result | Notes |
|---|---|---|---|---|
| 1 | Baseline script (hardcoded BG demosaic, gray world, gamma 1/2.2) | none | — | Not measurable: no ground truth, no way to see intermediate stages. Replaced. |
| 2 | 4 CFA layouts x 4 demosaic methods | PSNR / SSIM / Delta-E | nearest 18.89 dB, bilinear 20.90 dB, OpenCV 20.90 dB, Malvar 22.79 dB (RGGB) | Layouts agree within 0.15 dB. OpenCV reproduces the numpy bilinear output, validating both. |
| 3 | Demosaic, region split (RGGB) | PSNR / SSIM | smooth: bilinear 26.94 dB vs Malvar 24.45 dB; detail: bilinear 18.27 dB vs Malvar 21.47 dB | Explains the PSNR/SSIM disagreement: Malvar wins on detail, loses on flat areas where it amplifies the dither. |
| 4 | Illuminant (0.55, 1.00, 1.35), 3 estimators + oracle | Delta-E 76 | cast 27.79, gray world 21.04, white patch 19.88, shades of gray 10.71, oracle 9.21 | Shades of gray is 1.50 Delta-E from the true-illuminant bound. |
| 5 | Gamma exponents 1.0, 1/1.8, 1/2.2, 1/2.8 | RMS contrast | 0.2122, 0.1921, 0.1810, 0.1662 | Mean luminance rises 0.319 to 0.535 at 1/2.2; encoding only. |
| 6 | 3x3 colour matrix, in-sample and held out | Delta-E 76 | before 9.84 (full), 8.35 (bottom half); in-sample 6.30; held out 7.04 | Held-out gain is 16%, so the matrix is not only fitting noise. |
| 7 | Unsharp mask 0.4, 0.6, 1.0 | PSNR / SSIM | 22.69 dB / 0.8490 at 0.0 down to 20.96 dB / 0.7804 at 1.0 | Sharpening raises contrast but loses fidelity; disabled by default. |
| 8 | Per-stage timing | ms | full pipeline 3.17 ms | 320x240, best of three. |

## 7. Decisions and rejected options

- **Nearest-neighbour demosaic** is kept only as a floor. It preserves every
  measured sample exactly and still scores 2.0 dB below bilinear, which is the
  evidence that interpolation is doing real work.
- **OpenCV bilinear** is kept as a cross-check, not as an independent method: it
  reproduces the numpy implementation, so it is counted once when comparing
  approaches.
- **Mean-normalised white-balance gains** were the first implementation. They
  made every estimator slightly wrong in brightness and obscured the comparison
  with the true-illuminant bound, so gains are now anchored on green.
- **A per-pixel illuminant map** was considered and rejected: the scene has one
  global illuminant, so a spatial estimator could not be validated here.
- **Sharpening** is not removed from the code because the brief asks for it, but
  it is off by default and documented as a fidelity loss.
- **Tone mapping / sRGB piecewise curve** was left out; a single power law keeps
  the effect of the exponent measurable with one parameter.

## 8. Real RAW data

The synthetic scene answers "how well does each stage reconstruct a known
truth". It cannot answer "does this run on a camera". `src/evaluate_real.py`
answers the second question separately, on a CC0 RAW file from raw.pixls.us,
and the two result files are kept apart on purpose.

The file supplies what the synthetic path has to assume: the CFA layout, the
black pedestal, the white level, the as-shot white-balance multipliers and a
camera-to-XYZ matrix. `src/realraw.py` reads those and never guesses them; the
pattern is converted from LibRaw's channel numbers, and the tile is rolled when
the visible area starts on an odd row or column.

What is measured without a ground truth:

- the frame's own statistics: per-channel means, saturated and pedestal
  fractions, and the noise floor in the quietest window of the frame;
- whether a reconstruction keeps the samples it was given (the measured-sample
  check), which is a correctness property, not a quality one;
- disagreement between implementations, which needs no reference;
- acutance against chroma noise in flat blocks, which is a trade-off rather
  than an error;
- agreement with LibRaw's own development of the same file, exposure aligned,
  which is a comparison target and not a truth.

Two things the real run cannot establish, and does not claim:

- **Absolute accuracy.** No real frame here has a known true colour image. The
  only accuracy numbers in this project remain the synthetic ones.
- **A colour matrix.** The camera-to-XYZ matrix in the file, composed with the
  sRGB primaries, does not reproduce LibRaw's render when applied to
  white-balanced data, so the real run uses the identity matrix and reports the
  composed matrix instead of using it. Reconstructing the camera's own
  normalisation is left open rather than approximated.

The pipeline runs on a centre crop rather than the whole frame because every
stage keeps a full-resolution array and the measurement machine has 2 GB of
memory; a crop is also the normal unit of a demosaic comparison.

## 9. Threats to validity

- One synthetic scene, one seed. Scene content drives the demosaic ranking, as
  the region table shows; a different scene could reorder bilinear and Malvar.
- The scene is noise-free apart from the dither, so no denoising stage is
  modelled and the noise sensitivity of Malvar is only partly exercised.
- Delta-E 76 is an old colour-difference formula; CIEDE2000 would rank small
  differences differently.
- The colour-correction fit uses the synthetic ground truth, which a real camera
  never has; the held-out row limits, but does not remove, that advantage.
- Timing depends on the machine and on OpenCV's threading.

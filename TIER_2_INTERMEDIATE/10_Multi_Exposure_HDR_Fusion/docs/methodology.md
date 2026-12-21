# Methodology — Multi-Exposure HDR Fusion for Harsh Desert Lighting

## 1. Problem

A single 8-bit frame records a limited slice of a desert scene. Expose for the
sunlit sand and the shadow under a dune goes to black; expose for the shadow and
the sand and sky clip to white. A bracket records different slices, and a
radiometric merge recombines them into one radiance map that covers the whole
range.

The merge divides each frame by its exposure time to estimate scene radiance.
That division is only correct if the times are the times the camera used,
because the ratio between two frames' times fixes the radiance ratio between
them. An earlier version of this project assigned 1/16, 1/4 and 1.0 seconds to a
three-frame bracket without reading anything from the files. For a bracket that
was not shot at exactly those times, the merge is dividing by the wrong numbers
and the radiance map is wrong in a way that no tone mapping can repair. That is
the defect this version fixes, and section 8 quantifies what it cost.

## 2. Inputs and assumptions

- Two or more 8-bit frames of the same scene, the same pixel size, aligned.
- Exposure times in seconds, from EXIF or given on the command line.
- The frames are sRGB-encoded (JPEG, PNG), so decoding uses the sRGB transfer
  function. A camera whose response differs from sRGB contributes a small error
  in the darkest codes; section 8 measures it.
- No camera-response calibration is performed. This is a deliberate choice:
  calibration needs a well-spread bracket and is unstable on three frames, and
  assuming sRGB keeps the tool usable on a single command.

## 3. Stage 1 — exposure metadata

`src/hdr_fusion/exposure.py` resolves one time per frame, in this order:

1. `ExposureTime` (EXIF tag 33434), read from the primary IFD and from the Exif
   sub-IFD (`0x8769`), because cameras usually write it to the sub-IFD while
   some tools write it to the primary one.
2. `ShutterSpeedValue` (tag 37377), an APEX value, converted with `t = 2 ** -Tv`.
3. An explicit time from `--exposures`, which overrides both.

Behaviour when metadata is missing:

- Every frame lacking a time → `MissingExposureMetadataError`. The message lists
  the files and shows the `--exposures` form that fixes it. No image content is
  inspected to guess a time; estimating exposure from image statistics would put
  a fabricated number into a radiometric calculation.
- A partial bracket (some frames with EXIF, some without) → the same error. Mixing
  measured and invented times is worse than either, because the ratio between
  frames is what the merge uses.
- Duplicate times, non-positive times, or a time count that does not match the
  frame count → `ExposureError`.

The command-line tool reports which route each time came from (`exif` or
`explicit`), so a run can be audited afterwards.

## 4. Stage 2 — linearisation

Each frame is converted from 8-bit sRGB codes to linear light with the sRGB
electro-optical transfer function:

```
L = x / 12.92                              for x <= 0.04045
L = ((x + 0.055) / 1.055) ** 2.4           otherwise,  x = code / 255
```

## 5. Stage 3 — merge

The merge follows Debevec & Malik (1997). For each frame *i* with time *t_i*:

```
E_i = L_i / t_i
w(z) = exp(-16 (z - 0.5)^2),  set to 0 for z <= 0.02 or z >= 0.98
E = sum_i w(z_i) E_i / sum_i w(z_i)
```

The weight peaks at mid-grey and is zero where a channel is saturated or
crushed, so a clipped channel never contributes. Where every frame is clipped —
a pixel brighter than the darkest exposure can hold, or darker than the longest —
the merge falls back to the frame whose code is closest to mid-grey and reports
the fraction of channel values that happened (`fallback_fraction`). Those pixels
are bounded but carry no detail; hiding them would overstate the result.

The radiance map is in units proportional to scene radiance, with the camera
constant folded in. The absolute scale is not observable from a bracket alone,
which is why every error figure below is computed after fitting one global scale.

## 6. Stage 4 — tone mapping

Three mappers, all of which preserve each pixel's chromaticity and replace only
its luminance *L*. `Ld` is the mapped luminance and the output is
`radiance * (Ld / L)`, then encoded as `value ** (1 / gamma)` and quantised.

**reinhard** (default):

```
Ls = (key / geometric_mean(L)) * L
Lw = percentile(Ls, white_percentile)        (or --white)
Ld = Ls * (1 + Ls / Lw^2) / (1 + Ls)
```

Defaults: `key = 0.18`, `white_percentile = 99.9`, `gamma = 2.2`,
`saturation = 1.0`. Reinhard is the default because it needs no per-scene tuning
beyond the key, and because a percentile white point is robust to a single
specular pixel.

**log**:

```
Ld = log10(1 + bias * L) / log10(1 + bias * max(L))
```

`bias` (default 5.0) controls how far the shadows are lifted. The lift also
amplifies sensor noise in deep shadows, which is visible as colour speckle; the
log mapper therefore rewards a cleaner bracket than Reinhard does.

**linear**: `Ld = L / percentile(L, white_percentile)`. No compression; it clips
exactly like a camera JPEG and serves as a control.

`saturation` interpolates between the colour-preserved render (1.0) and grey
(0.0). Every parameter is exposed on the command line; none is baked into the
code.

## 7. Synthetic benchmark

Real brackets have no ground truth: the radiance that produced them is unknown,
so an error figure can only be estimated. `scripts/benchmark.py` therefore
generates scenes whose radiance map is known exactly.

**Scene** (`src/hdr_fusion/synthetic.py`): a desert at harsh midday. A sky with
a zenith-to-horizon gradient and haze, a small sun disc, a dune skyline, sand
with three texture octaves, wind ripples and dune ridges, a deep cast shadow, and
scattered rocks with a lit face and a dark side. Radiance spans roughly 11 stops
across the bulk of the frame, with the sun well above that.

**Camera**: the response is the sRGB opto-electronic transfer function applied to
`radiance * exposure_time`, followed by Poisson-Gaussian noise in the code domain
(`sigma = sqrt(0.35 * code + 0.8^2)`), 8-bit quantisation, and hard saturation at
255. Frames are written as JPEG (quality 94) carrying the exposure time in EXIF,
and the pipeline reads those files, so the EXIF path is exercised end to end.

**Bracket**: 3 to 5 frames, spaced 1.5 to 3 stops apart, metered so the middle
frame puts the scene median near 18 % of the sensor range. That is what leaves
the brightest frame clipping the sunlit sand and the darkest frame crushing the
shadow — the situation the merge has to fix.

**Reproducibility**: one seed drives everything. Scene *i* draws from
`default_rng([seed, i, stream])`, so any single scene can be rebuilt on its own
and the whole run repeats exactly.

## 8. Metrics

All definitions live in `src/hdr_fusion/metrics.py` and are shared by the
command-line report and the benchmark.

- **Clipped pixel**: any channel at 250 or above (highlights) or 5 or below
  (shadows). Measured per channel because a saturated channel loses its colour,
  even when the pixel's luminance is still below white.
- **Valid dynamic range (stops)**: the estimate is scaled by
  `s = median(estimate / reference)`; a pixel counts as recovered when
  `|log2(estimate / (s * reference))| <= 0.5`, i.e. within half a stop of ground
  truth. The reported range is `log2(p99 / p1)` of the ground-truth radiance over
  the recovered pixels. This is the range over which the output is *right*, not
  merely non-zero.
- **Radiance RMSE (stops)**: `sqrt(mean(log2(estimate / (s * reference))^2))`
  over every pixel where both are positive.
- **PSNR**: `10 log10(255^2 / MSE)` between the pipeline's 8-bit output and a
  reference image made by tone mapping the ground-truth radiance with the same
  mapper and parameters. For the naive baseline the reference is built with its
  own tone curve (Reinhard, gamma 1.5) so the comparison does not mix in the
  difference between two tone mappers.

## 9. Experiment log

Run on 30 synthetic scenes, seed 20261220, 320x240, tolerance 0.5 stops:

```
python scripts/benchmark.py --scenes 30 --seed 20261220 --width 320 --height 240
```

Runtime about 13 s on one core, Python 3.10.12, NumPy 2.2.6, OpenCV 4.10.0. Full per-scene
records are in `docs/results/benchmark.json`.

Brackets rendered (mean ± std over 30 scenes):

| Quantity | Mean ± std |
|---|---|
| Scene dynamic range (stops) | 10.89 ± 1.13 |
| Bracket exposure span (stops) | 6.47 ± 1.87 |
| Brightest input, highlights clipped | 67.40 ± 13.76 % |
| Darkest input, shadows clipped | 12.53 ± 8.12 % |
| Best single frame, valid dynamic range | 9.64 ± 0.76 stops |

Pipelines:

| Pipeline | Highlights clipped | Shadows clipped | Valid DR (stops) | DR gain vs best single frame (stops) | Radiance RMSE (stops) | PSNR (dB) |
|---|---|---|---|---|---|---|
| Naive baseline (invented times) | 0.01 ± 0.01 % | 0.00 ± 0.00 % | 2.72 ± 0.84 | -6.92 ± 0.99 | 0.92 ± 0.26 | 12.76 ± 0.73 |
| Pipeline, invented times | 0.47 ± 0.84 % | 0.02 ± 0.05 % | 5.05 ± 3.52 | -4.59 ± 3.41 | 0.58 ± 0.35 | 27.32 ± 4.17 |
| Pipeline, EXIF times | 0.55 ± 1.00 % | 0.09 ± 0.18 % | 10.25 ± 1.05 | +0.62 ± 0.38 | 0.11 ± 0.02 | 34.40 ± 1.13 |

Reading the table:

- Highlight clipping in the fused output falls from 67 % in the brightest input
  to 0.55 %. The residual is the tone mapper putting the brightest, tinted sky at
  the top of the 8-bit range, not data lost in the merge: in those pixels the
  recovered radiance is still within 0.06 to 0.13 stops of ground truth (median).
- The radiance error of the pipeline with real exposure times is 0.11 stops,
  against 0.92 for the original algorithm — a factor of eight.
- The valid range extends 0.62 stops beyond the best single frame. That is a
  smaller gain than the clipping numbers suggest, and it is the honest result: an
  8-bit sRGB frame already spans about ten stops to within half a stop, so what
  fusion mostly buys here is the removal of clipped regions and better
  signal-to-noise in the shadows, not a dramatic extension of measurable range.
- The invented-times row is the current pipeline fed the same fabricated times as
  the baseline. Its error varies from 0.2 to 1.9 stops across scenes: when the
  bracket really is spaced at two stops, the invented 1/16, 1/4, 1.0 sequence
  matches the true spacing up to a global scale, and the merge survives. It fails
  in proportion to how far the real spacing is from the invented one.

### Camera-response mismatch

The same 30 scenes rendered through gamma 2.4 with a 1 % black level, while the
pipeline still assumes sRGB:

| Pipeline | Valid DR (stops) | Radiance RMSE (stops) | PSNR (dB) |
|---|---|---|---|
| Naive baseline | 2.46 ± 0.70 | 1.18 ± 0.24 | 12.00 ± 0.57 |
| Pipeline, invented times | 3.41 ± 1.46 | 0.80 ± 0.26 | 26.92 ± 3.44 |
| Pipeline, EXIF times | 5.99 ± 0.55 | 0.50 ± 0.15 | 32.37 ± 1.22 |

The cost of assuming sRGB on a camera that is not sRGB is about 0.4 stops of
radiance error, concentrated in the darkest codes. Response calibration would
reduce it and is listed as future work.

### Refusal check

The benchmark also rewrites one bracket without EXIF and runs the pipeline on it.
The run stops with `MissingExposureMetadataError` and no output file is written.

## 10. Failure cases observed

- Pixels beyond every frame's range: 0.28 ± 0.42 % of channel values had no usable
  frame. They are bounded but carry no detail, and the sun disc is always one of
  them.
- Residual output clipping: 0.55 % of pixels keep a channel at 250 or above, all
  in the brightest sky. Radiance there is accurate; the display is at the top of
  its range.
- Scenes where the bracket was short (3 stops of span) still work, but the
  pipeline has less redundancy: single-frame noise survives into the merge.

## 11. Limitations

- **Ghosting**: the merge assumes the frames are aligned and the scene is static.
  A moving subject appears once per frame and is averaged into a ghost. No
  alignment, deghosting or motion rejection is implemented; the stretch goal
  remains open. This is the largest gap between the tool and a production HDR
  merge.
- **Assumed response**: the pipeline assumes sRGB. Cameras that deviate show
  extra error in the darkest codes (measured in section 9).
- **8-bit inputs only**: 16-bit or raw frames would remove the quantisation floor
  that limits the shadow end.
- **No lens correction**: vignetting and distortion are not modelled, so a real
  bracket with heavy vignetting will show a brightness mismatch between frames
  near the corners.
- **Synthetic benchmark**: the scenes are generated, not photographed. They cover
  a wide radiance range with realistic noise and clipping, but they are not a
  substitute for a real bracketed dataset; the numbers describe how the merge
  behaves, not how a particular camera behaves.

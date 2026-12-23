# 10. Multi-Exposure HDR Fusion for Harsh Desert Lighting

Merge a bracketed exposure set of a high-contrast scene into one radiance map and
one displayable image. Exposure times are read from the files; the tool refuses to
run rather than invent them.

## Objective

Recover highlight and shadow detail that no single frame of a desert scene holds.
The sunlit sand, the sky and the shadow under a dune span about eleven stops,
which a single 8-bit frame cannot record. A bracket records different slices of
that range, and a radiometric merge recombines them.

## What it does

## Overview

Fuses a bracket of differently exposed photographs into one image that keeps detail in both the
shadows and the highlights, using the recorded exposure times rather than assuming them.

## Problem statement

A single 8-bit frame cannot hold the radiance range of a real scene. Fusing without knowing the
exposure ratios produces a plausible-looking image with the wrong radiance, which is why the
project renders brackets from a known radiance map and measures against it.

## Objectives

- Recover radiance from a bracket using the real exposure times.
- Tone map the result so it is viewable without clipping.
- Measure the error against known radiance, not by eye.
- Degrade honestly when exposure metadata is missing.

## Algorithms

Radiance recovery from the exposure stack, weighted merging by per-pixel reliability (clipping
and noise), and tone mapping (Reinhard with gamma). The synthetic renderer supplies a camera
model with a known response, so the recovered radiance can be compared with the truth.

## System architecture

`src/hdr_fusion/` holds the camera model, the merge and the tone mapping; `scripts/` renders
the example scenes; `docs/results/scene*_inputs/` holds the committed inputs so the documented
command runs on a fresh clone.

1. **Reads the exposure times** from EXIF (`ExposureTime`, or `ShutterSpeedValue`
   as a fallback), or takes them explicitly. If any frame has no time, the run
   stops and says which files need one.
2. **Linearises** each frame with the sRGB transfer function.
3. **Merges** the bracket with the Debevec & Malik weighted average, where a
   saturated or crushed channel gets zero weight and contributes nothing.
4. **Tone maps** the radiance map with Reinhard (default), a logarithmic mapper, or
   a linear control, with every parameter on the command line.
5. **Reports** the exposures it used and where each came from, the clipping in
   each input and in the output, and how much of the frame had no usable frame.

## Setup

Python 3.10+. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For the tests and the benchmark, also install the development requirements:

```bash
pip install -r requirements-dev.txt
```

## Usage

```bash
# No camera needed: render a synthetic bracket, then fuse it
python scripts/make_examples.py
python src/main.py docs/results/scene1_inputs/*.jpg -o data/output/fused.jpg

# Or point it at your own bracket; exposure times come from the files
python src/main.py shots/*.jpg -o data/output/fused.jpg

# No usable EXIF: give the times in the same order as the files
python src/main.py dark.jpg mid.jpg bright.jpg --exposures 1/2000,1/250,1/30

# Choose a tone mapper and its parameters
python src/main.py shots/*.jpg --tonemap log --bias 8 --gamma 2.4

# Also write the merged radiance map, and print the report as JSON
python src/main.py shots/*.jpg --radiance-out data/output/fused.hdr --json
```

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | `data/output/fused.jpg` | output image |
| `--exposures` | from EXIF | times in seconds, in file order, e.g. `1/2000,1/250,1/30` |
| `--tonemap` | `reinhard` | `reinhard`, `log` or `linear` |
| `--key` | `0.18` | Reinhard middle-grey key |
| `--white` | from percentile | Reinhard white point in radiance units |
| `--white-percentile` | `99.9` | percentile mapped to white |
| `--saturation` | `1.0` | colour: 0 grey, 1 as captured, above 1 exaggerated |
| `--gamma` | `2.2` | display encoding gamma |
| `--bias` | `5.0` | log mapper shadow lift |
| `--radiance-out` | off | write the merged radiance map as `.hdr` |
| `--json`, `--quiet` | off | machine-readable report, or no output |

Exit code is 0 on success and 2 when the inputs cannot be used, with the reason on
stderr.

## What happens when exposure metadata is missing

The merge divides each frame by its exposure time, so a wrong or invented time
makes the radiance map wrong. The tool therefore never estimates a time from image
content.

- **All frames have EXIF**: used as-is. The report marks each time `exif`.
- **Some frames have EXIF, some do not**: the run stops. Mixing measured and
  invented times is worse than either, because the merge depends on the ratio
  between frames.
- **No frame has EXIF**: the run stops, lists the files, and shows the
  `--exposures` form that fixes it.
- **Times given with `--exposures`**: used as-is and marked `explicit`. This is the
  supported route for exported or re-encoded frames, which usually lose their EXIF.

Other input problems stop the run with a specific message: an unreadable file, a
file that is not an image, frames that differ in pixel size, fewer than two
frames, and duplicated exposure times.

## Tone mapping

| Mapper | Formula | Parameters |
|---|---|---|
| `reinhard` (default) | `Ld = Ls (1 + Ls/Lw^2) / (1 + Ls)`, `Ls = key/geomean(L) * L` | `key`, `white` or `white_percentile` |
| `log` | `Ld = log10(1 + bias*L) / log10(1 + bias*max(L))` | `bias` |
| `linear` | `Ld = L / percentile(L, white_percentile)` | `white_percentile` |

All three keep each pixel's chromaticity and replace only its luminance, then
encode with `gamma` and quantise to 8 bits. Reinhard is the default because it
needs no per-scene tuning beyond the key and a percentile white point is not
thrown off by a single specular pixel. `linear` is a control: it clips like a
camera JPEG and shows what the merge alone contributes. In the log mapper a
higher `bias` lifts the shadows further and flattens contrast, and the lift makes
sensor noise visible as colour speckle in deep shadows, so it rewards a clean
bracket more than Reinhard does.

## Layout

```
src/hdr_fusion/exposure.py   exposure times from EXIF or the command line, and the refusal
src/hdr_fusion/io.py         loading, size checks, sRGB transfer functions
src/hdr_fusion/merge.py      Debevec & Malik weighted merge
src/hdr_fusion/tonemap.py    the three tone mappers
src/hdr_fusion/metrics.py    clipping, dynamic range, error and PSNR definitions
src/hdr_fusion/pipeline.py   end-to-end orchestration and the text report
src/hdr_fusion/cli.py        argument parsing
src/hdr_fusion/synthetic.py  ground-truth scenes and the camera model
src/hdr_fusion/baseline.py   the original invented-exposure algorithm, kept for comparison
src/main.py                  entry point
scripts/benchmark.py         the reproducible benchmark
scripts/evaluate_cambridge.py real-photograph evaluation against the Cambridge reference stacks
scripts/make_examples.py     regenerates docs/results/
tests/                       pytest suite
docs/methodology.md          method, metric definitions, experiment log
docs/results/                benchmark output and example images
```

## Results

### How these numbers were produced

The numbers below are measured, not estimated, and they come from a synthetic
benchmark with an exact ground truth: each scene's radiance map is generated, so
the radiance the bracket was rendered from is known. Real brackets have no such
reference.

- Command: `python scripts/benchmark.py --scenes 30 --seed 20261220 --width 320 --height 240`
- Seed: **20261220**, 30 scenes, 320x240 frames, 3 to 5 frames per bracket spaced
  1.5 to 3 stops apart.
- Camera model: sRGB response, Poisson-Gaussian sensor noise, 8-bit quantisation,
  JPEG quality 94, exposure times written to EXIF and read back by the pipeline.
- Runtime: 6.5 s on one core (Python 3.10.12, NumPy 2.2.6, OpenCV 5.1.0), which is the version
  `requirements.txt` pins and the one these numbers were measured on. The naive baseline is the
  only row that moves with the OpenCV version, because it calls OpenCV's Debevec merge: on 4.10.0
  the same scenes give 12.76 dB and 2.72 stops, on 5.1.0 they give 13.32 dB and 2.74 stops. The
  two current pipelines reproduce to six decimals on either version, and the comparison the table
  draws is unaffected.
- Full per-scene records: `docs/results/benchmark.json`. Table:
  `docs/results/benchmark.md`.

### What the brackets look like

| Quantity | Mean ± std over 30 scenes |
|---|---|
| Scene dynamic range | 10.89 ± 1.13 stops |
| Bracket exposure span | 6.47 ± 1.87 stops |
| Brightest input, highlights clipped | 67.40 ± 13.76 % |
| Darkest input, shadows clipped | 12.53 ± 8.12 % |
| Best single frame, valid dynamic range | 9.64 ± 0.76 stops |

### Pipeline comparison

`naive_original` is the previous algorithm: invented exposure times, no
linearisation, OpenCV Debevec merge, Reinhard at gamma 1.5. `fixed_invented_times`
is the current pipeline fed the same invented times, which isolates what the
exposure metadata alone is worth. `fixed_exif_times` reads the real times.

| Pipeline | Highlights clipped | Shadows clipped | Valid DR (stops) | DR gain vs best single frame (stops) | Radiance RMSE (stops) | PSNR (dB) |
|---|---|---|---|---|---|---|
| Naive baseline (invented times) | 0.01 ± 0.00 % | 0.01 ± 0.01 % | 2.74 ± 0.86 | -6.89 ± 1.00 | 0.92 ± 0.27 | 13.32 ± 0.91 |
| Pipeline, invented times | 0.47 ± 0.84 % | 0.02 ± 0.05 % | 5.05 ± 3.52 | -4.59 ± 3.41 | 0.58 ± 0.35 | 27.32 ± 4.17 |
| Pipeline, EXIF times | 0.55 ± 1.00 % | 0.09 ± 0.18 % | 10.25 ± 1.05 | +0.62 ± 0.38 | 0.11 ± 0.02 | 34.40 ± 1.13 |

What the columns mean:

- **Highlights / shadows clipped**: share of pixels with any channel at 250 or
  above, or 5 or below, in the output image.
- **Valid DR**: the range of scene radiance, in stops, that the output reproduces
  to within half a stop of ground truth.
- **DR gain**: that range minus the same measure for the best single frame of the
  bracket.
- **Radiance RMSE**: error of the recovered radiance map against ground truth, in
  stops, after fitting one global scale.
- **PSNR**: against the ground-truth radiance tone mapped with the same mapper.

### What the numbers say

- The radiance error drops from 0.92 stops (invented times) to 0.11 stops (EXIF
  times), a factor of eight. Highlight clipping in the output falls from 67 % in
  the brightest input to 0.55 %.
- The residual 0.55 % is the tone mapper placing the brightest sky at the top of
  the 8-bit range, not data lost in the merge: in those pixels the recovered
  radiance is still within 0.06 to 0.13 stops of ground truth (median).
- The valid range extends 0.62 stops past the best single frame. That is smaller
  than the clipping figures suggest, and it is the honest result: an 8-bit sRGB
  frame already spans about ten stops to within half a stop, so what fusion buys
  here is the removal of clipped regions and better signal-to-noise in the
  shadows, not a dramatic extension of measurable range.
- The invented-times row varies from 0.2 to 1.9 stops of error across scenes.
  When a bracket really is spaced at two stops, the fabricated 1/16, 1/4, 1.0
  sequence matches its spacing up to a global scale and the merge survives; the
  error grows with the distance between the real spacing and the invented one.

### Camera-response mismatch

The same scenes rendered through gamma 2.4 with a 1 % black level, while the
pipeline still assumes sRGB:

| Pipeline | Valid DR (stops) | Radiance RMSE (stops) | PSNR (dB) |
|---|---|---|---|
| Naive baseline | 2.49 ± 0.71 | 1.18 ± 0.24 | 12.48 ± 0.62 |
| Pipeline, invented times | 3.41 ± 1.46 | 0.80 ± 0.26 | 26.92 ± 3.44 |
| Pipeline, EXIF times | 5.99 ± 0.55 | 0.50 ± 0.15 | 32.37 ± 1.22 |

Assuming sRGB on a camera that is not sRGB costs about 0.4 stops of radiance
error, concentrated in the darkest codes.

### Example output

`docs/results/` holds two synthetic scenes: the input frames, the fused result,
the naive baseline result, and a side-by-side comparison
(`scene1_comparison.jpg`, `scene2_comparison.jpg`). Regenerate them with:

```bash
python scripts/make_examples.py
```

### Real photographs: Cambridge deghosting dataset

The synthetic suite has an exact ground truth but no real camera. The same pipeline is also measured on the Cambridge "Multi-exposure image stacks for testing HDR deghosting" dataset (Karađuzović-Hadžiabdić, Hasic Telalovic and Mantiuk, DOI 10.17863/CAM.6881, CC BY 4.0). Apollo was not serving the archive when this was measured, so the JPEG stacks were taken from the first author's GitHub mirror of the same dataset (`kanita-hadziabdic/HDR`); the licence and attribution are those stated for the dataset at the DOI above. Each scene comes with a test stack captured with motion and misalignment and a **motion-free reference stack** of the same scene; fusing both with the same code and comparing the two results shows what the scene's motion costs. The JPEG stacks are 8-bit and carry real EXIF exposure times (0.125, 0.25, 0.5, 1 and 2 s, one stop apart), so the pipeline reads real metadata rather than being handed numbers.

Four scenes from image set 1 were used - `complex`, `handheld`, `lolm`, `sosm` - with frames downscaled to 900 px on the longest side to keep the run inside the memory of the test machine. The dataset itself is not committed.

| Scene | Motion type | Radiance error vs reference (stops) | Display PSNR (dB) | Highlights clipped, fused | Highlights clipped, reference |
|---|---|---|---|---|---|
| complex | complex, several moving objects | 0.851 | 22.59 | 1.41% | 1.82% |
| handheld | static scene, hand-held camera | 1.117 | 19.95 | 6.43% | 1.54% |
| lolm | large object, large motion | 0.815 | 22.70 | 0.88% | 0.71% |
| sosm | small object, small motion | 0.091 | 47.13 | 6.22% | 6.68% |

Mean radiance error **0.718 +/- 0.381 stops**, mean display PSNR **28.09 +/- 11.04 dB**.

- The near-static scene (`sosm`) is almost perfect: 0.09 stops of radiance error and 47 dB, because the merge's only assumption - that the frames line up - holds.
- The three scenes with real motion sit at 0.8 to 1.1 stops and 20 to 23 dB. That is the cost of having no deghosting, measured on real photographs rather than modelled ones: the moving subject is averaged into a ghost at each of its positions, and the error is concentrated on it.
- Highlight clipping in the hand-held scene rises to 6.43% against 1.54% in the reference, because the misaligned frames contribute wrong radiance near the brightest regions instead of being rejected.

Reproduce (the dataset is not committed; download the JPEG stacks of image set 1 from the DOI above and point `--data-root` at the extracted folder):

```bash
python scripts/evaluate_cambridge.py --data-root /path/to/exposure_stacks
```

Records are in `docs/results/cambridge.json`; `docs/results/cambridge/` holds one side-by-side figure (mid exposure, fused ghosted stack, fused reference stack). The script is not part of the test suite: it needs the dataset, and the suite runs without any external file.

### What is synthetic and what is not

Everything in the synthetic Results sections above is measured on **synthetic scenes**:
generated radiance maps, rendered through a modelled camera, with modelled noise
and JPEG compression. The ground truth is exact because the scenes are generated,
which is what makes the error figures meaningful. Those numbers describe how the
merge behaves on this camera model, not how any particular camera performs. The
Cambridge section above is the real-photograph counterpart: real camera files,
real motion, and a motion-free reference stack instead of a generated one. The pipeline code itself is the real pipeline: the
benchmark writes JPEG files, puts exposure times in their EXIF, and runs the same
`run_pipeline` the command line uses.

## Tests

```bash
python -m pytest
```

118 tests, covering exposure parsing from EXIF-like metadata, the refusal when
exposures are missing or partial, the merge on a synthetic bracket with a known
response, the clipping reduction end to end, the output range of each tone
mapper, mismatched image sizes, unreadable input, and the command-line exit codes.
No test needs an external file: every image is generated inside the test.

## Limitations

- **Ghosting on moving subjects is not handled.** The merge assumes the frames are
  aligned and the scene is static, so a moving subject is averaged into a ghost at
  each of its positions. There is no alignment, deghosting or motion rejection.
  This is the largest gap between this tool and a production HDR merge, and this is measured above on the Cambridge scenes: 0.8 to 1.1 stops of radiance error against the motion-free reference wherever the scene moves.
- The camera response is assumed to be sRGB. A camera that deviates adds error in
  the darkest codes, measured above at about 0.4 stops.
- Inputs are 8-bit. The quantisation floor limits how deep the shadows can go;
  16-bit or raw frames would go further.
- Vignetting and lens distortion are not corrected, so a real bracket with strong
  vignetting will show brightness mismatch between frames near the corners.
- Pixels beyond every frame's range (0.28 % of channel values, the sun among them)
  are bounded but carry no detail.

## Responsible use

Use images you have the right to use. The tool reads exposure metadata and pixel
data only; it does not upload anything. Do not publish other people's photographs
without permission.

## Future improvements

- Real camera brackets, which would test the noise model rather than only the geometry of the
  exposure stack.
- Alignment between frames, which handheld brackets need and a tripod render does not.
- Local tone mapping operators, which global Reinhard cannot match for high dynamic range.

## References

- Benchmark records: `docs/results/benchmark.json`
- What is synthetic and what is not: the Results section above
- Dataset position: `docs/dataset_sources.md`

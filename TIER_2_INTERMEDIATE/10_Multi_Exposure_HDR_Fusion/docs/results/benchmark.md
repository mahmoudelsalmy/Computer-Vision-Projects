# Benchmark results

- Command: `python scripts/benchmark.py --scenes 30 --seed 20261220 --width 320 --height 240`
- Seed: 20261220, scenes: 30, frame size: 320x240
- Tolerance for a recovered pixel: 0.5 stops
- Runtime: 13.1 s on Linux-7.3.4-x86_64-with-glibc2.35

## Brackets rendered

| Quantity | Mean ± std | Median | Range |
|---|---|---|---|
| Scene dynamic range (stops) | 10.89 ± 1.13 | 11.00 | 8.43 to 12.85 |
| Bracket exposure span (stops) | 6.47 ± 1.87 | 6.36 | 3.30 to 10.50 |
| Brightest input, highlights clipped (%) | 67.40 ± 13.76 | 69.02 | 41.60 to 90.35 |
| Darkest input, shadows clipped (%) | 12.53 ± 8.12 | 10.10 | 4.04 to 36.62 |
| Best single frame, valid DR (stops) | 9.64 ± 0.76 | 9.56 | 7.71 to 10.86 |
| Channel values with no usable frame (%) | 0.28 ± 0.42 | 0.07 | 0.00 to 1.75 |

## Pipeline comparison

| Pipeline | Highlights clipped | Shadows clipped | Valid DR (stops) | DR gain vs best single frame (stops) | Radiance RMSE (stops) | PSNR vs reference (dB) |
|---|---|---|---|---|---|---|
| Naive baseline (invented times) | 0.01 ± 0.01 | 0.00 ± 0.00 | 2.72 ± 0.84 | -6.92 ± 0.99 | 0.92 ± 0.26 | 12.76 ± 0.73 |
| Pipeline, invented times | 0.47 ± 0.84 | 0.02 ± 0.05 | 5.05 ± 3.52 | -4.59 ± 3.41 | 0.58 ± 0.35 | 27.32 ± 4.17 |
| Pipeline, EXIF times | 0.55 ± 1.00 | 0.09 ± 0.18 | 10.25 ± 1.05 | 0.62 ± 0.38 | 0.11 ± 0.02 | 34.40 ± 1.13 |

## Camera-response mismatch

Same scenes rendered through gamma 2.4 with a 1% black level while the pipeline still assumes sRGB. This isolates the cost of the response assumption.

| Pipeline | Highlights clipped | Shadows clipped | Valid DR (stops) | DR gain vs best single frame (stops) | Radiance RMSE (stops) | PSNR vs reference (dB) |
|---|---|---|---|---|---|---|
| Naive baseline (invented times) | 0.01 ± 0.01 | 0.00 ± 0.00 | 2.46 ± 0.70 | -2.76 ± 0.72 | 1.18 ± 0.24 | 12.00 ± 0.57 |
| Pipeline, invented times | 0.37 ± 0.66 | 0.00 ± 0.00 | 3.41 ± 1.46 | -1.80 ± 1.43 | 0.80 ± 0.26 | 26.92 ± 3.44 |
| Pipeline, EXIF times | 0.39 ± 0.58 | 0.00 ± 0.00 | 5.99 ± 0.55 | 0.77 ± 0.35 | 0.50 ± 0.15 | 32.37 ± 1.22 |

## Refusal check

One bracket was rewritten without EXIF. The pipeline stopped with `MissingExposureMetadataError` instead of inventing times: raised = True.

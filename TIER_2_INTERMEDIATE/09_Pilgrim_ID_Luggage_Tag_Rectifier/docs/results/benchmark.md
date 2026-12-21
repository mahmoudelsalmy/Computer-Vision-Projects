# Benchmark results — Pilgrim ID & Luggage-Tag Rectifier

All numbers below were produced by the script in this repository on synthetic data. No real identity document or tag photograph was used.

## Reproduce

```bash
python scripts/benchmark.py --cases 120 --seed 20261220 --out docs/results --examples 4
```

- Seed: `20261220`
- Cases: 120 scenes of 1000x760 px, cards rendered at 640 px wide
- Success threshold: mean corner error <= 5.0 px
- Environment: Python 3.10.12, OpenCV 5.1.0, NumPy 2.2.6, font `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`
- Generated: 2026-12-20T21:40:05+0200 in 93.65 s

## Rectification

| Metric | Value |
|---|---|
| Cases | 120 |
| Detection failures | 0 |
| Detection rate | 100.0% |
| Rectification success rate (<= 5 px) | 95.8% |
| Cases within 2 px | 109 (90.8%) |
| Cases within 5 px | 115 (95.8%) |
| Cases within 10 px | 118 (98.3%) |
| Mean corner error (detected cases) | 1.74 px |
| Median corner error | 1.25 px |
| 90th percentile corner error | 1.98 px |
| Worst corner error | 15.09 px |

## Enhancement (label region)

Baseline is the rectified, unenhanced card: RMS contrast 41.75, entropy 5.837 bits, Michelson contrast 0.648, channel spread 0.244.

| Configuration | RMS contrast | Δ RMS | Entropy (bits) | Δ entropy | Michelson | Δ Michelson | Channel spread | Δ spread |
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
| shades-of-gray + flatten + CLAHE | 45.53 | +3.78 | 6.701 | +0.864 | 0.681 | +0.033 | 0.018 | -0.226 |

Default configuration: **shades-of-gray + flatten + CLAHE**.

## Text recognition

Engine: tesseract 4.1.1. Region: ground-truth label box of the rectified card. Cases: 120.

| Stage | Mean CER | Median CER | 90th percentile | Exact matches |
|---|---|---|---|---|
| Rectified, unenhanced | 0.0197 | 0.0000 | 0.0291 | 90 |
| After enhancement | 0.0273 | 0.0227 | 0.0526 | 58 |

The reference text is the label printed on the synthetic card; the machine-readable strip along the bottom of the card is not part of the reference.

## Notes

- Every scene is rendered and degraded in-process: colour casts, directional and blob shadows, specular highlights, vignetting, optional defocus, perspective, in-plane rotation and sensor noise.
- Corner error is the mean Euclidean distance between the four detected corners and the ground-truth corners, in pixels of the rendered scene.
- The label region used for the enhancement and OCR metrics is the ground-truth box of the printed label, mapped into the rectified card, so the measurement isolates enhancement from layout error.

# Automatic Document & ID Scanner

A classical computer vision scanner that detects a photographed page, rectifies its perspective, and creates contrast-enhanced color and black-and-white outputs.

## Features

- Contour-based page detection on grayscale and CLAHE-normalized edge maps, using fixed and image-adaptive Canny thresholds.
- Convex quadrilateral checks and deterministic corner ordering.
- Four-point perspective correction with bounds checks and output-size safety limits.
- LAB luminance enhancement with CLAHE and adaptive Gaussian thresholding.
- Manual four-corner fallback for difficult backgrounds.
- Optional edge and corner debug previews.
- Explicit errors for invalid images, unusable corners, detection failure, and output write failure.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

From this project directory:

```bash
python src/main.py data/input/sample.jpg
```

Outputs are written to `data/output/`:

- `scan_color.png` — rectified, contrast-enhanced color image.
- `scan_bw.png` — adaptive-threshold black-and-white image.

Save intermediate previews with:

```bash
python src/main.py data/input/sample.jpg --debug
```

For difficult backgrounds, pass four points in original-image pixel coordinates. The order can be arbitrary:

```bash
python src/main.py data/input/sample.jpg --corners "120,80;900,100;880,1200;100,1180"
```

All four points must be finite, distinct, convex, non-degenerate, and within the image bounds.

The perspective warp is limited by default to 10,000 pixels per side and 40,000,000 output pixels total. Inputs that would exceed those limits are rejected before allocating the output.

## Tests

Install requirements and run the project tests from this folder:

```bash
pytest -q
```

The tests use generated images and exercise normal scanning, corner validation, malformed inputs, out-of-bounds corners, no-document failure, and warp size limits. They do not establish dataset performance.

Current result on this revision: `25 passed in 0.26s` (`python -m pytest -q`, Python 3.11, OpenCV 4.10.0, NumPy 2.2.6).

## Evaluation

`scripts/benchmark.py` builds a reproducible benchmark with exact ground truth. Each case renders a page-like image on a cluttered, textured background, projects it through a randomised homography (scale, ±12° rotation, per-corner jitter), then applies a linear lighting gradient, sensor noise and JPEG compression at a random quality between 55 and 90. The projected page corners are recorded as ground truth before detection runs.

For every case the benchmark records:

- whether the detector returned a quadrilateral at all;
- corner localisation error, the mean Euclidean distance in pixels between the four matched corners, with correspondence chosen to minimise total distance so the measure does not depend on corner ordering;
- IoU between the detected and ground-truth quadrilaterals, computed exactly by convex polygon clipping;
- wall-clock runtime of the full pipeline: detection, perspective warp and enhancement.

A case counts as a success when the detector returns a quadrilateral with IoU ≥ 0.50 against the ground truth.

### Results

120 cases, seed `20261220`, Python 3.11, OpenCV 4.10.0, NumPy 2.2.6, CPU only.

| Metric | Value |
| --- | --- |
| Cases | 120 |
| Detection rate | 100.0 % (120 / 120) |
| Success rate (IoU ≥ 0.50) | 100.0 % (120 / 120) |
| Mean corner error | 6.14 px |
| Median corner error | 2.33 px |
| Mean IoU | 0.9719 |
| Median IoU | 0.9896 |
| Mean runtime per image | 31.85 ms |
| 95th percentile runtime | 37.59 ms |

Reproduce with:

```bash
python scripts/benchmark.py --cases 120 --seed 20261220 --examples 3 --examples-dir docs/results
```

The command rewrites `docs/results/benchmark_results.json`, which holds the per-case ground truth, detected corners, IoU, corner error and runtime, and regenerates the example images in `docs/results/`. The table above comes from one run on one machine; runtime depends on the hardware.

### Error distribution

Corner error has a long tail. The median is 2.33 px, the 90th percentile 20.24 px, the 95th percentile 24.73 px, and the worst case 46.41 px (IoU 0.814). 13 of 120 cases exceed 20 px of mean corner error.

![Corner error histogram](docs/results/corner_error_histogram.png)

The worst cases share one failure mode: a background object touching the page is merged into the selected contour, so the returned quadrilateral extends past the page edge while still keeping most of the page inside it. That is the area-ranking limitation described in `docs/methodology.md`, not a corner-ordering error.

### Example outputs

Case 0: input with ground truth in green and the detected quadrilateral in red, then the rectified colour scan and the black-and-white scan.

![Case 0 input](docs/results/case_000_input.jpg)
![Case 0 corners](docs/results/case_000_corners.jpg)
![Case 0 colour scan](docs/results/case_000_scan_color.jpg)
![Case 0 black-and-white scan](docs/results/case_000_scan_bw.png)

Case 1:

![Case 1 input](docs/results/case_001_input.jpg)
![Case 1 colour scan](docs/results/case_001_scan_color.jpg)
![Case 1 black-and-white scan](docs/results/case_001_scan_bw.png)

Case 2:

![Case 2 input](docs/results/case_002_input.jpg)
![Case 2 colour scan](docs/results/case_002_scan_color.jpg)
![Case 2 black-and-white scan](docs/results/case_002_scan_bw.png)

### What these numbers do not show

- The benchmark is synthetic. The pages are rendered, not photographed, so their edges are crisp and there is no motion blur, defocus, occlusion, folded or torn paper, specular highlight, or perspective beyond the ranges the generator produces.
- No real-world document corpus was evaluated. These numbers are a reproducible regression baseline with known ground truth, not a field-accuracy claim.
- A 100 % detection rate on this set means the benchmark does not separate a strong detector from a mediocre one. It is a floor, and the error tail above shows where the current heuristic breaks.
- OCR accuracy, document-type classification and identity-document checks are out of scope and were not measured.

## Dataset guidance

Use consented document-like images or synthetic documents with fictional details. Do not add real identity documents or sensitive personal information to this public repository. The input and output folders are intentionally empty; no sample image or dataset is bundled.

Detection rate, corner accuracy, IoU and runtime are measured on the synthetic ground-truth benchmark described in [Evaluation](#evaluation). No real-world document corpus has been evaluated. OCR, document classification and identity verification are not implemented.

## Limitations

The detector is a contour-based heuristic. It can fail when page edges are occluded, very blurred, low contrast, folded, or confused with strong background edges; the error tail in [Evaluation](#evaluation) shows background clutter touching the page pulling the detected quadrilateral outward. Manual corners are available as a fallback. CLAHE and adaptive thresholding can amplify paper texture, shadows, and noise. This educational scanner does not verify identity documents.

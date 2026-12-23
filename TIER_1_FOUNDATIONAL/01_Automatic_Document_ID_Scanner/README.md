# Automatic Document & ID Scanner

A classical computer vision scanner that detects a photographed page, rectifies its perspective, and creates contrast-enhanced color and black-and-white outputs.

## Features

## Overview

A photographed page is a quadrilateral in a scene that also contains desks, hands, glare and
other paper. This project finds that quadrilateral, orders its corners, warps it flat and
enhances the result for reading, with a manual four-corner fallback when detection is not
trustworthy.

## Problem statement

Detecting a page in a real photograph is hard for three reasons: the border is often broken by
blur, glare or an object lying on the page; a large background rectangle can look like a page
to a contour-based detector; and a plausible-looking but wrong quadrilateral silently produces
a bad scan. The last one is the failure that matters, because nothing downstream can tell.

## Objectives

- Detect the page in real photographs across different backgrounds, including cluttered ones.
- Reject candidates that do not follow real image edges instead of returning a wrong page.
- Produce readable enhanced outputs and a machine-readable summary for batch use.
- State where it still fails rather than smoothing that over.

## Algorithms

Seven edge and region maps feed a candidate search. Each convex four-corner candidate is
ranked by edge support, the fraction of its perimeter lying on a real image edge, weighted by
area; implausible corner angles are rejected. The winning quadrilateral's sides are then
refitted to the edge pixels along them and neighbouring lines intersected, which removes the
outward bias of a dilated edge band. Perspective correction is a four-point homography, and
enhancement is LAB luminance equalisation with CLAHE plus adaptive thresholding for the
black-and-white output.

## System architecture

`src/` holds detection, geometry, enhancement and the CLI. Detection returns a quadrilateral
and its confidence; the CLI either warps with it or falls back to the corners the user passes.
Every failure mode has its own exception type, so a batch job can distinguish "no page found"
from "the file could not be read".

- Page detection from seven edge and region maps: luminance and CLAHE Canny maps with fixed and image-adaptive thresholds, a per-channel colour edge map, and Otsu region masks on blurred luminance and saturation. The region masks recover pages whose border is broken by blur, glare or an object lying on the page.
- Candidate ranking by edge support: each convex four-corner candidate is scored by the fraction of its perimeter that lies on a real image edge, weighted by its area, so a large background rectangle no longer outranks the page. Candidates whose corner angles are implausible for a page are rejected, and a candidate whose perimeter does not follow image edges is reported as no detection instead of as a page.
- Corner refinement: each side of the winning quadrilateral is refitted to the edge pixels along it, and neighbouring lines are intersected, which removes the outward bias of the dilated edge band.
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
# a synthetic sample ships with the project, so this runs on a fresh clone
python src/main.py data/input/sample.jpg
```

`data/input/sample.jpg` is rendered by `scripts/make_sample.py`: a fictional page
with no real names or identity data, projected onto a desk with a lighting gradient
and sensor noise. Re-render it with `python scripts/make_sample.py`, or point the
command at your own photograph.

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

Current result on this revision: `50 passed` (`python -m pytest -q`, Python 3.10.12, OpenCV 5.1.0, NumPy 2.2.6). Six of the tests were added with the detector change: page on a plain light background, page with an occluding object, corner accuracy after refinement, cluttered background with no page, flat image, and ranking of an edge-free rectangle against a page-like quadrilateral.

## Evaluation

Two evaluations back the numbers below. A synthetic benchmark with exact ground truth measures the pipeline's geometry on rendered pages, and a bounded subset of a real photographed-document collection measures the same pipeline, with the same metrics, on handheld captures. The synthetic set is the reproducible regression baseline; the real set is the field check.

### Synthetic rendered pages

`scripts/benchmark.py` builds a reproducible benchmark with exact ground truth. Each case renders a page-like image on a cluttered, textured background, projects it through a randomised homography (scale, ±12° rotation, per-corner jitter), then applies a linear lighting gradient, sensor noise and JPEG compression at a random quality between 55 and 90. The projected page corners are recorded as ground truth before detection runs.

For every case the benchmark records:

- whether the detector returned a quadrilateral at all;
- corner localisation error, the mean Euclidean distance in pixels between the four matched corners, with correspondence chosen to minimise total distance so the measure does not depend on corner ordering;
- IoU between the detected and ground-truth quadrilaterals, computed exactly by convex polygon clipping;
- wall-clock runtime of the full pipeline: detection, perspective warp and enhancement.

A case counts as a success when the detector returns a quadrilateral with IoU ≥ 0.50 against the ground truth.

### Results

120 cases, seed `20261220`, Python 3.10.12, OpenCV 5.1.0, NumPy 2.2.6, CPU only.

| Metric | Value |
| --- | --- |
| Cases | 120 |
| Detection rate | 100.0 % (120 / 120) |
| Success rate (IoU ≥ 0.50) | 100.0 % (120 / 120) |
| Mean corner error | 2.66 px |
| Median corner error | 0.24 px |
| Mean IoU | 0.9855 |
| Median IoU | 0.9987 |
| Mean runtime per image | 92.4 ms |
| 95th percentile runtime | 103.4 ms |

Reproduce with:

```bash
python scripts/benchmark.py --cases 120 --seed 20261220 --examples 3 --examples-dir docs/results
```

The command rewrites `docs/results/benchmark_results.json`, which holds the per-case ground truth, detected corners, IoU, corner error and runtime, and regenerates the example images in `docs/results/`. The table above comes from one run on one machine; runtime depends on the hardware.

### Error distribution

Corner error has a long tail. The median is 0.24 px and the 90th percentile 2.95 px, but the 95th percentile is 22.09 px and the worst case 27.88 px: 10 of 120 cases exceed 20 px of mean corner error. Every case is still detected and still above IoU 0.50.

![Corner error histogram](docs/results/corner_error_histogram.png)

The worst cases share one failure mode: a strong background edge touching the page merges with the page edge in the edge map, so the selected quadrilateral extends past the page edge while still keeping most of the page inside it. That is the remaining limitation described in `docs/methodology.md`, not a corner-ordering error.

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

### Real photographed pages (SmartDoc 2015 Challenge 1)

`scripts/fetch_smartdoc.py` streams a bounded subset of the SmartDoc 2015 Challenge 1 collection and `scripts/evaluate_real.py` scores the detector on it with the metrics defined above. The collection is 24,889 frames from 150 handheld captures of printed pages taken with a tablet on five backgrounds, and the page quadrilateral of every frame is annotated by the dataset authors. The frames are real 1920 × 1080 captures with motion blur, defocus, perspective, shadows and clutter.

| | |
| --- | --- |
| Dataset | SmartDoc 2015 Challenge 1, <https://github.com/jchazalon/smartdoc15-ch1-dataset> |
| Licence | CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/> |
| Attribution | SmartDoc 2015 Challenge 1 dataset by Jean-Christophe Burie, Joseph Chazalon, Mickaël Coustaty, Sébastien Eskenazi, Muhammad Muzzamil Luqman, Maroua Mehri, Nibal Nayef, Jean-Marc Ogier, Sophea Prum and Marçal Rusinol, licensed CC BY 4.0 |
| Subset | one document of each of the six types (`*001`) on all five backgrounds, five frames per clip: 150 frames from 30 clips |

Selection is deterministic and has no random seed: the same six document identifiers on the same five backgrounds, every tenth frame of a clip considered, and within each clip the fully visible frames spread evenly. A frame is used only when its annotated page lies entirely inside the image, because a corner outside the frame cannot be localised; every one of the 150 selected frames met that condition. No frame or annotation is committed to the repository.

Reproduce with:

```bash
python scripts/fetch_smartdoc.py
python scripts/evaluate_real.py
```

The first command streams the 1.0 GB archive once, verifies the published SHA-256, keeps the selected frames under `data/input/smartdoc/` and writes a manifest with the licence, the attribution and the selection. The second writes `docs/results/smartdoc_real.json` and `docs/results/smartdoc_real.md`.

#### Results on real frames

150 frames, 30 clips, Python 3.10.12, OpenCV 5.1.0, NumPy 2.2.6, CPU only.

| Metric | Value |
| --- | --- |
| Frames | 150 |
| Detection rate | 80.0 % (120 / 150) |
| Success rate (IoU ≥ 0.50) | 70.7 % (106 / 150) |
| Mean corner error (successful) | 4.99 px |
| Median corner error (successful) | 2.34 px |
| 90th percentile corner error | 8.97 px |
| Worst corner error | 55.00 px |
| Mean IoU (detected) | 0.8904 |
| Median IoU (detected) | 0.9865 |
| Mean runtime per frame | 71.2 ms |
| 95th percentile runtime | 85.5 ms |

| Background | Scene | Frames | Detection | Mean IoU | Mean corner error |
| --- | --- | --- | --- | --- | --- |
| background01 | light wooden table | 30 | 93.3 % | 0.9468 | 2.12 px |
| background02 | desk with strong window light and shadow | 30 | 100.0 % | 0.9839 | 3.11 px |
| background03 | dark red surface | 30 | 100.0 % | 0.9910 | 1.80 px |
| background04 | plain light table | 30 | 86.7 % | 0.8056 | 16.35 px |
| background05 | cluttered desk with cables, markers, a mug and a magazine | 30 | 20.0 % | 0.0243 | n/a |

On this revision detection is 80.0 % and success at IoU ≥ 0.50 is 70.7 %, against 34.7 % and 34.0 % for the previous single-source contour detector measured on the same 150 frames. The gain comes from two changes: region masks on blurred luminance and saturation recover the page outline where the edge map is broken, which is what fixed the plain light table (0 of 30 detections before, 26 of 30 now) and the wooden table (11 of 30 before, 28 of 30 now); and ranking candidates by edge support instead of by area alone keeps a large background rectangle from outranking the page.

When a quadrilateral is returned, the median corner error is 2.34 px and the median IoU 0.9865. The error tail is heavier than on rendered pages: the mean is 4.99 px and the worst successful frame is 55.00 px, because on a low-contrast surface the selected quadrilateral can follow the page shadow rather than the paper edge.

One background is still unsolved. On the cluttered desk (background05) the detector returns a quadrilateral in 6 of 30 frames and none of them is the page: the sheet is partly covered by a highlighter and a marker, a cable crosses it, and the stack of sheets under it has almost the same colour, so neither the edge maps nor the region masks produce a closed page outline. That is a real limitation, not a threshold to tune: a line-based or model-based page detector would be needed.

Corner error on the successful detections:

![Corner error histogram, real frames](docs/results/smartdoc_corner_error_histogram.png)

Best, median and worst detected frame, with the annotated page in green and the detected quadrilateral in red, and the rectified scan of the best one:

![Best real frame](docs/results/real_case_smartdoc_best.jpg)
![Median real frame](docs/results/real_case_smartdoc_median.jpg)
![Worst real frame](docs/results/real_case_smartdoc_worst.jpg)
![Rectified scan of the best real frame](docs/results/real_case_smartdoc_scan.jpg)

#### What the real numbers do not show

- The subset is 150 frames from 30 of the 150 capture clips, one document per type, and it excludes every frame in which the page leaves the image. A wider or easier selection would give different rates.
- The dataset annotates the page outline only. There is no reference scan, so rectification and enhancement quality are not measured on real frames, and no OCR is run.
- The captures are from a 2015 tablet. Their sensor noise, compression and lens are not those of a modern phone camera.

### What the synthetic numbers do not show

- The benchmark is synthetic. The pages are rendered, not photographed, so their edges are crisp and there is no motion blur, defocus, occlusion, folded or torn paper, specular highlight, or perspective beyond the ranges the generator produces.
- A 100 % detection rate on this set means the benchmark does not separate a strong detector from a mediocre one. It is a floor, and the error tail above shows where the current heuristic breaks. The real-frame results above are the field check that the synthetic set cannot provide.
- OCR accuracy, document-type classification and identity-document checks are out of scope and were not measured.

## Dataset guidance

Use consented document-like images or synthetic documents with fictional details. Do not add real identity documents or sensitive personal information to this public repository. The input and output folders are intentionally empty; no sample image or dataset is bundled.

The only external data used here is the SmartDoc 2015 Challenge 1 subset, which `scripts/fetch_smartdoc.py` downloads under CC BY 4.0 and which stays under `data/input/`. Detection rate, corner accuracy, IoU and runtime are measured on that subset and on the synthetic ground-truth benchmark described in [Evaluation](#evaluation). OCR, document classification and identity verification are not implemented.

## Limitations

The detector is a contour-and-region heuristic. It still fails when the page outline is genuinely broken, which is the cluttered-desk case in [Evaluation](#evaluation): 0 of 30 frames succeeded there, against 20 of 30 on the plain light table it used to miss entirely. It can also follow a strong shadow instead of the paper edge on a low-contrast surface, which is where the real-frame error tail comes from (worst successful frame 55.00 px). A page smaller than 4 % of the frame area is not considered at all. Manual corners are available as a fallback. CLAHE and adaptive thresholding can amplify paper texture, shadows, and noise. This educational scanner does not verify identity documents.

## Future improvements

- The cluttered-desk class still fails on all 30 frames of the SmartDoc subset, and the
  failure is understood rather than fixed: the page edge is occluded on more than one side.
- A learned edge detector in place of the hand-tuned maps is the obvious next step, at the
  cost of a model dependency this project currently does not have.
- Per-frame temporal tracking for video capture, which the current single-image API does not
  use.

## References

- SmartDoc 2015 Challenge 1 dataset, CC BY 4.0: https://github.com/jchazalon/smartdoc15-ch1-dataset
- Dataset details and licence: `docs/dataset_sources.md`
- Measured results and the failure analysis: `docs/results/`

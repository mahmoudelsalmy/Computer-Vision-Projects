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

Current result on this revision: `44 passed` (`python -m pytest -q`, Python 3.10.12, OpenCV 4.10.0, NumPy 2.2.6).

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

150 frames, 30 clips, Python 3.10.12, OpenCV 4.10.0, NumPy 2.2.6, CPU only.

| Metric | Value |
| --- | --- |
| Frames | 150 |
| Detection rate | 34.7 % (52 / 150) |
| Success rate (IoU ≥ 0.50) | 34.0 % (51 / 150) |
| Mean corner error (successful) | 3.77 px |
| Median corner error (successful) | 3.74 px |
| 90th percentile corner error | 5.40 px |
| Worst corner error | 6.63 px |
| Mean IoU (detected) | 0.9622 |
| Median IoU (detected) | 0.9817 |
| Mean runtime per frame | 35.5 ms |
| 95th percentile runtime | 45.5 ms |

| Background | Scene | Frames | Detection | Mean IoU | Mean corner error |
| --- | --- | --- | --- | --- | --- |
| background01 | light wooden table | 30 | 36.7 % | 0.9841 | 3.36 px |
| background02 | desk with strong window light and shadow | 30 | 53.3 % | 0.9737 | 5.00 px |
| background03 | dark red surface | 30 | 80.0 % | 0.9846 | 3.15 px |
| background04 | plain light table | 30 | 0.0 % | n/a | n/a |
| background05 | cluttered desk with cables, markers, a mug and a magazine | 30 | 3.3 % | 0.0000 | n/a |

The detector is accurate when it finds the page and unreliable about finding it. When a quadrilateral is returned, the median corner error is 3.74 px and the median IoU 0.98, close to the synthetic figures. Detection, however, drops from 100 % on rendered pages to 34.7 % on real frames, and the misses are not spread evenly: they concentrate on the two backgrounds where the page has almost no edge contrast with the surface (background04, 0 of 30) or where objects lie on and around it (background05, 1 of 30). The one background05 detection is the CD case beside the page, at IoU 0.00, which is the area-ranking failure described in `docs/methodology.md` showing up on real data. Only 7 of the 98 misses are frames whose annotated page covers less than the 8 % of the frame area the detector requires, so the area floor does not explain the rest: the page edge itself is not being found. Frames are 1920 × 1080 and are resized to 1200 px for detection, so a page occupies fewer pixels here than in the synthetic cases, which is part of why the runtime is 35.5 ms rather than 31.9 ms.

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

The detector is a contour-based heuristic. It can fail when page edges are occluded, very blurred, low contrast, folded, or confused with strong background edges; the error tail in [Evaluation](#evaluation) shows background clutter touching the page pulling the detected quadrilateral outward. The real-frame results show the same weakness from the other side: on a plain light table the page is missed in 30 of 30 frames, and on a cluttered desk the largest qualifying contour is a CD case. Manual corners are available as a fallback. CLAHE and adaptive thresholding can amplify paper texture, shadows, and noise. This educational scanner does not verify identity documents.

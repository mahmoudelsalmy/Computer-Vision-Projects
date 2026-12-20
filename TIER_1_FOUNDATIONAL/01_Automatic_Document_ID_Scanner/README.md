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

## Dataset guidance

Use consented document-like images or synthetic documents with fictional details. Do not add real identity documents or sensitive personal information to this public repository. The input and output folders are intentionally empty; no sample image or dataset is bundled.

No dataset-based detection, corner accuracy, OCR, or runtime metrics are claimed. Dataset validation should be reported only after a suitable dataset is collected and evaluated.

## Limitations

The detector is a contour-based heuristic. It can fail when page edges are occluded, very blurred, low contrast, folded, or confused with strong background edges. Manual corners are available as a fallback. CLAHE and adaptive thresholding can amplify paper texture, shadows, and noise. This educational scanner does not verify identity documents.

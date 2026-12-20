# Automatic Document & ID Scanner

A classical-computer-vision scanner that converts a perspective-distorted phone photo of a page into a flattened, enhanced scan.

## Features
- Automatic page-boundary detection with blur, Canny edges, contour approximation and convex-quadrilateral filtering.
- Four-point perspective correction using a homography and `cv2.warpPerspective`.
- Contrast enhancement with LAB/CLAHE.
- Adaptive-threshold black-and-white output for document readability.
- Manual four-corner fallback for difficult backgrounds.
- Optional debug previews to inspect edge and corner detection.

## Pipeline
1. Read the original image.
2. Resize a copy for detection while preserving the scale factor.
3. Convert to grayscale, blur, detect edges and find contours.
4. Select the largest plausible convex four-corner contour.
5. Map the four corners to a rectangular output plane.
6. Enhance local contrast and generate an adaptive-threshold scan.

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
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
- `scan_color.png` — flattened, contrast-enhanced color image.
- `scan_bw.png` — adaptive-threshold black-and-white image.

Save intermediate detection previews:

```bash
python src/main.py data/input/sample.jpg --debug
```

If automatic detection fails, pass four points from the **original image**. Point order is flexible:

```bash
python src/main.py data/input/sample.jpg --corners "120,80;900,100;880,1200;100,1180"
```

Coordinates are pixel positions in the original image. The scanner sorts the four points automatically.

## Test
Install dependencies and run:

```bash
pytest -q
```

## Dataset plan
Collect 30–50 consented document-like images with variation in:
- Perspective angle and camera distance.
- Bright, dim and uneven illumination.
- Light and dark backgrounds.
- Clean pages, textured paper and mild shadows.

Do not upload real identity documents or sensitive personal information to this public repository. Use synthetic documents or documents with fictional details.

## Evaluation plan
For each image, record:
- Whether a page was detected correctly.
- Whether all four corners lie on the page boundary.
- Whether the output is rectangular without visible clipping.
- OCR character error rate (optional stretch metric).
- Runtime per image and failure cases.

No accuracy or runtime result is claimed until the test set has actually been run.

## Limitations
The automatic detector is contour-based and may fail when the page boundary is occluded, blends into the background, is heavily folded, or has strong shadows. The manual-corner mode is provided as a fallback. This project is an educational scanner, not a secure identity-document verification system.

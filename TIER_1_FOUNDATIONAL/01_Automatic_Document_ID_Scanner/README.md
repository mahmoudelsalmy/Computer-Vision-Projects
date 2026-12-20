# 01. Automatic Document & ID Scanner

## Objective
Rectify an angled phone photo of a page or ID into a clean scan.

## Required pipeline
Canny edges → contour/corner detection → four-point homography → warpPerspective → adaptive threshold.

## Data
Capture 30–50 document/page photos at varied angles and lighting.

## Implementation status
This repository includes an initial code baseline for the core classical-vision stage or data preparation workflow. It is a starting implementation, not a claim of validated performance. Dataset-dependent training, calibration, thresholds and quantitative evaluation must be completed and reported using real data.

## Stretch goal
Automatic Hough-line corner detection and batch searchable-PDF export.

## Setup
Python 3.10+. From this directory:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Layout
- `src/main.py`: project entry point / baseline.
- `data/input/`: place original inputs here (not committed).
- `data/output/`: generated results (not committed).
- `docs/`: methodology and experiment notes.

## Responsible use and limitations
Use consented or appropriately licensed data. Do not upload private identity documents or identifiable faces. The crowd-density proxy is not a safety instrument; the medical-image model is not for diagnosis or clinical decisions.

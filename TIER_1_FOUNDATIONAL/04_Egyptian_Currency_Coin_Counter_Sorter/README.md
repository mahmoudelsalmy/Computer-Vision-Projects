# 04. Egyptian Currency Coin Counter & Sorter

## Objective
Detect scattered coins and estimate denomination from calibrated size.

## Required pipeline
Blur → HoughCircles → radius calibration → denomination bins → total.

## Data
Overhead coin photos with known reference object and verified coin radii.

## Implementation status
This repository includes an initial code baseline for the core classical-vision stage or data preparation workflow. It is a starting implementation, not a claim of validated performance. Dataset-dependent training, calibration, thresholds and quantitative evaluation must be completed and reported using real data.

## Stretch goal
Color/texture checks for similar-sized denominations.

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

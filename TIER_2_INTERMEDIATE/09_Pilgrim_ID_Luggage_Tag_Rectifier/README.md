# 09. Pilgrim ID & Luggage-Tag Rectifier

## Objective
Rectify ID/tag photos and improve uneven outdoor illumination.

## Required pipeline
Four-corner homography → white balance → CLAHE/local contrast → optional OCR.

## Data
ID/tag-style images under harsh mixed lighting; use synthetic or consented non-sensitive samples.

## Implementation status
This repository includes an initial code baseline for the core classical-vision stage or data preparation workflow. It is a starting implementation, not a claim of validated performance. Dataset-dependent training, calibration, thresholds and quantitative evaluation must be completed and reported using real data.

## Stretch goal
Tesseract OCR and character accuracy evaluation.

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

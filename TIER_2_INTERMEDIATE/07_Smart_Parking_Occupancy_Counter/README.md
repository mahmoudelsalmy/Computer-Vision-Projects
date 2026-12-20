# 07. Smart Parking Occupancy Counter

## Objective
Classify fixed parking-bay regions as occupied or empty over video.

## Required pipeline
Define bay ROIs → background/edge-density features → per-bay classification → temporal smoothing.

## Data
Fixed-camera parking-lot video and manually defined bay polygons.

## Implementation status
This repository includes an initial code baseline for the core classical-vision stage or data preparation workflow. It is a starting implementation, not a claim of validated performance. Dataset-dependent training, calibration, thresholds and quantitative evaluation must be completed and reported using real data.

## Stretch goal
Log occupancy over time and plot occupancy rate.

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

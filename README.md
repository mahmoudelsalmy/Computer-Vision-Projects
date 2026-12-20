# Computer Vision Projects Portfolio

A structured portfolio of the 18 standalone project briefs in the CSE381/CSE5635 Computer Vision Capstone & Portfolio Project Catalog.

## Project tiers

- **Tier 1 — Foundational (Projects 01–06):** classical image processing and geometry.
- **Tier 2 — Intermediate (Projects 07–12):** calibration, tracking, ISP, HDR and marker-based AR.
- **Tier 3 — Advanced (Projects 13–18):** machine learning, deep learning and higher-level vision systems.

Each project lives in its own directory and includes its own README, dependencies, source code and data instructions. No dataset, model metric, or experimental result is fabricated. Add the required data locally before running data-dependent experiments.

## Repository status

Initial implementation scaffold and runnable classical-vision baselines are being added. Advanced training and evaluation workflows require the datasets specified in each project README.

## General setup

Use Python 3.10 or newer. Create a virtual environment in the selected project directory and install that project's `requirements.txt`.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

# Dataset sources: Project 08 (Produce Sizer)

## Status: no licensed real photograph dataset

- **What was searched:** published fruit and produce datasets with a printed scale reference in the frame, recorded in `docs/real-data.md`.
- **Outcome:** none of the candidates found was both licensed for this use and downloadable unattended, so the project does not claim a real-photograph result. `docs/real-data.md` records the search rather than leaving the gap unexplained.
- **Licence position:** the single real photograph used for early development came from Wikimedia Commons under CC BY 2.0 and is attributed in the README.

## Synthetic benchmark and committed sample

- **Name:** the project's renderer with a known marker and known object scale.
- **Committed sample:** `data/input/sample.jpg` plus `data/input/sample_truth.json`, four items at a known scale, so `python -m src.cli data/input/sample.jpg ...` runs on a fresh clone.
- **Measured:** 55.33 / 52.33 / 50.20 / 45.25 mm against a truth of 55 / 52 / 50 / 45 mm on the four committed items.
- **Labelling:** every number in the size tables is synthetic and the README says so in a section titled "What is synthetic and what is real".
- **Committed data:** the sample image and its truth file only.

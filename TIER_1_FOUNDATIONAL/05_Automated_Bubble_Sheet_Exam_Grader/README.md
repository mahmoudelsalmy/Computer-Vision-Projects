# 05. Automated Bubble-Sheet Exam Grader

Rectify a photographed multiple-choice answer sheet and grade it against an answer key.

The printable sheet and the grader come from one description: `src/bubblesheet/template.py`
defines the page as fractions of its width and height, the renderer draws the PDF from that
description, and the grader locates the bubble grid in the rectified image using the same
coordinates. The sheet and the code cannot drift apart.

## Pipeline

## Overview

Grades a photographed multiple-choice answer sheet: it rectifies the sheet, locates the bubble
grid from the same description that renders the sheet, and reports the marked answers.

## Problem statement

A bubble sheet is a rigid grid under perspective, and the same sheet printed at a different
size or photographed at an angle must grade identically. Detecting the grid by eye-tuned
coordinates breaks as soon as the layout changes, so the grid description is shared between the
renderer and the detector.

## Objectives

- Rectify the sheet from its four corners.
- Locate the bubble grid from a layout description rather than hardcoded coordinates.
- Grade against a key and report per-question outcomes.
- Keep the synthetic benchmark exact and state how far the real-photo evidence goes.

## Algorithms

Corner detection and four-point rectification, adaptive thresholding for filled bubbles, and
grid location driven by the layout description. Grading compares per-bubble fill fractions
against a key, with the threshold chosen on the synthetic set where the truth is exact.

## System architecture

`src/` holds rectification, grid location and grading behind one CLI. `evaluation/` holds the
dataset fetch, the real-photo verdicts and their recorded sources.

1. **Sheet detection.** The four corner markers are found as dark solid blobs; the four that
   enclose every other blob are the sheet corners. The largest-area quadrilateral over the
   convex hull of all dark blobs is rotation invariant and ignores stray marks.
2. **Orientation.** Three markers are squares and the bottom-left marker is a circle. Four
   identical squares would be indistinguishable after a 180 degree rotation; the circle makes
   the sheet's orientation recoverable from the marker shapes alone.
3. **Rectification.** The marker quadrilateral is warped onto the canonical marker positions
   (A4 at 150 dpi, 1240 x 1754 px), which puts every scan in the template's coordinate frame.
4. **Grid extraction.** Bubble-sized circular contours are detected in the rectified image and
   matched to the expected cells. When at least 90 percent match within a third of a cell
   pitch, the detected centres replace the template centres, which absorbs printer scaling and
   residual warp. Otherwise the template centres are used and the grid source is reported.
5. **Scoring.** The image is divided by its own blurred copy to remove uneven lighting, then
   thresholded once. Adaptive thresholding is deliberately not used: inside a filled bubble the
   local mean is dark too, so a local threshold hollows the mark out and understates the fill.
   Fill is the fraction of dark pixels in the core of each bubble.
6. **Decision.** The strongest bubble above `--min-fill` is the answer. A second bubble above
   `--min-fill` and within `--review-ratio` of the strongest marks the question for review
   instead of guessing.
7. **Grading.** The answer key is compared question by question. Reviewed questions are
   excluded from the score and listed; blanks count as incorrect.

## The answer sheet

`assets/answer_sheet_template.pdf` (300 dpi, A4) is generated, never hand-drawn:

```bash
python src/main.py render-template
```

Layout: 40 questions, 5 choices, two columns of 20 rows. Four corner markers of 4 percent of
the page width sit 7 percent in from each edge; the bottom-left one is a circle. The header
carries name, student ID, date and group fields. Regenerating the template rewrites both the
PNG and the PDF, and a test fails if the committed PNG differs from what the renderer produces.

## Setup

Python 3.10+. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Grade one sheet against a key given as letters
python src/main.py grade data/input/sheet_01.jpg --key "ABCDEABCDE..." --save-dir data/output

# Read the key from a file (letters, or numbered lines such as "1 A")
python src/main.py grade sheet.jpg --key-file key.txt --save-dir data/output

# Only report whether the sheet can be found and rectified
python src/main.py detect sheet.jpg --save-dir data/output

# Regenerate the printable template
python src/main.py render-template --out-dir assets
```

The `grade` command prints the score, the review list, the blank list and the per-question
answers, and can also write a JSON result with `--json`.

### Manual override for difficult scans

Two escape hatches, both in the original or canonical pixel space:

```bash
# Give the four page corners yourself, in source pixels
python src/main.py grade sheet.jpg --key "ABCD" --corners "120,80;900,100;880,1200;100,1180"

# Keep automatic rectification but supply the grid: x0,y0,step_x,step_y in canonical pixels
python src/main.py grade sheet.jpg --key "ABCD" --grid "210.8,371.5,72.5,58.8"
```

`--no-grid-refine` keeps the template grid, `--no-outline-fallback` requires the markers, and
`--min-fill` / `--review-ratio` change the two decision thresholds.

## Layout

- `src/main.py`: command-line entry point.
- `src/bubblesheet/template.py`: page layout and renderer (PNG and PDF).
- `src/bubblesheet/detect.py`: marker detection, orientation, rectification, fallbacks.
- `src/bubblesheet/grid.py`: bubble detection and grid matching.
- `src/bubblesheet/imageops.py`: loading, illumination flattening, ink mask.
- `src/bubblesheet/scoring.py`: fill measurement and per-question decisions.
- `src/bubblesheet/grading.py`: key parsing and score computation.
- `src/bubblesheet/pipeline.py`: end-to-end run and the scoring overlay.
- `src/bubblesheet/synth.py`: filled-sheet generator used by the tests and the evaluation.
- `tests/`: pytest suite, no downloaded data required.
- `evaluation/`: dataset fetch, evaluation run, and the recorded real-photo verdicts.
- `docs/results/`: measured output and example images.
- `assets/`: generated template PNG and PDF.

## Results

Measured with `python evaluation/run_evaluation.py`. Generated sheets are filled copies of the
committed template; the "captured" set adds perspective, rotation, uneven light, shadow, blur,
sensor noise, JPEG compression and downscaling to roughly 1000 px. The answer key is a fixed
pseudo-random 40-letter key (`ABCD...` pattern recorded in `docs/results/metrics.json`).

| Experiment | Sheets | Questions | Question accuracy | Single-answer accuracy | Sheet score error (mean / max) | Review rate | Runtime |
|---|---|---|---|---|---|---|---|
| Generated, clean | 12 | 480 | 100.00% | 100.00% | 0.0 / 0 | 3.12% | 0.76 s |
| Generated, captured | 24 | 960 | 100.00% | 100.00% | 0.0 / 0 | 3.96% | 1.20 s |
| Third-party photographs | 30 images | — | — | — | — | — | 0.68 s |

On the generated sets, every sheet was detected from its markers, every orientation was
resolved, the refined grid matched in every sheet, all 47 blank questions were reported blank,
and all 38 deliberately double-marked questions were flagged for review.

Third-party photographs are the public sample images from the
[OMRChecker project](https://github.com/Udayraj123/OMRChecker), which use other
answer-sheet layouts. They are not committed here: `evaluation/fetch_real_photos.py` downloads
them from the OMRChecker repository at run time, and the per-image source URL is recorded in
`evaluation/fetch_real_photos.py`. OMRChecker publishes one licence for the whole repository,
the MIT licence (Copyright (c) 2024-present Udayraj Deshmukh and other contributors, see
`LICENSE` in that repository); it has no separate licence for the sample photographs, which are
community-contributed scans of real answer sheets. That repository licence is the only grant the
photographs carry. They are used only for detection and rectification, because no answer key
exists for them. All 30 were located and rectified; inspecting each rectified image against its
original, 26 of 30 are correctly rectified (whole sheet, upright in frame, no skew) and 25 of 30
also have the text the right way up. Five images have at least one failure: four have incorrect page geometry, and one additional image is geometrically correct but rotated sideways. The per-image verdicts are recorded in
`evaluation/real_photo_labels.json`. The method that succeeded is reported per image: markers on
5, page outline on 15, bright-page region on 10.

The two decision thresholds were calibrated on a separate block of ten generated sheets, sweeping
`min_fill` from 0.20 to 0.45 and `review_ratio` from 0.40 to 0.80. All 30 threshold pairs reached
100 percent question accuracy on that block, so the sweep cannot discriminate and the committed
defaults (0.30 and 0.60) were kept. The saturation is itself a result: generated marks are far
cleaner than human marks, so these thresholds are not validated for real handwriting.

### Reproduce

```bash
# optional, and only if you accept the identifier risk described below
python evaluation/fetch_real_photos.py --accept-identifier-risk --out-dir data/real_photos
python evaluation/run_evaluation.py --only generated --eval-sheets 24 --clean-sheets 12
python evaluation/run_evaluation.py --only real --real-dir data/real_photos
python evaluation/run_evaluation.py --only calibration
```

The third-party phase is opt-in twice over: `fetch_real_photos.py` downloads
nothing without `--accept-identifier-risk`, and `run_evaluation.py` skips the
phase unless `--real-dir` is given. The scans are photographs of real, filled
answer sheets, so a name, roll number, class or exam code may be readable on the
page, and the students in them did not agree to appear in this repository. That
is why the download is not the default, why no photograph or crop of one is
committed (the example images are generated sheets the project renders itself),
and why the phase is reported separately from the generated-sheet numbers.

Each phase merges into `docs/results/metrics.json` and rewrites `docs/results/summary.md`.
`docs/results/example_input.png`, `example_rectified.png` and `example_scored.png` show one
captured sheet, its rectified form, and the scoring overlay. Those three come from a sheet the
project renders itself. The photograph pair `real_input.png` and `real_rectified.png` is written
into the `--out` directory only when `--only real` is run with `--real-examples`; neither file is
committed, and a run without that flag writes no crop of a third-party photograph at all.

## Test

```bash
pytest -q
```

51 tests, none of which download data: marker detection on a rendered sheet, corner positions,
rectification output size, orientation recovery after 90 and 180 degree rotation, marker
restoration after warping, fully filled sheet, blank sheet, multiple-marked question, light stray
mark, answer-key parsing, key length mismatch, unreadable and blank input, manual corners, manual
grid, the command-line interface, and a check that the committed template is the renderer's output.

## Limitations

- **Generated accuracy is not handwriting accuracy.** The numbers above come from marks drawn by
  the same renderer that draws the bubbles. They measure the geometric pipeline (detection,
  rectification, grid alignment, decision logic), not the variation in real pencil marks. Pencil
  that is lighter than the flattening threshold reads as blank; heavy pencil that spills outside
  a bubble can read as a second mark.
- Shadows, folds, creases and glare across a bubble change the measured fill. A fold through the
  grid shifts the detected centres and the template fallback then applies.
- Steep phone photographs still work while all four markers remain visible. If a marker is cut
  off, the fallbacks (page outline, bright-page region, printed-area box) produce a rectified
  page but no orientation, so an upside-down sheet can grade against the wrong questions.
- The marker detector is tuned for this template. On sheets with other layouts it can lock onto
  the wrong dark blobs, which is the main cause of the four failed rectifications above.
- The grid is fixed at 40 questions and 5 choices. A different sheet needs a new template and a
  matching render, not a flag.
- A question with two marks is flagged, never resolved. Reviewed questions are excluded from the
  score, so the reported score is a lower bound until they are resolved by hand.
- A 90 degree rotated landscape sheet is rectified to portrait; orientation is only recoverable
  from this template's markers.

## Responsible use and limitations

Use consented or appropriately licensed data. Answer sheets carry student names and identifiers,
so keep scans local and delete them when they are no longer needed. This is a grading aid, not an
authoritative result: reviewed questions and borderline scores should be confirmed by a person.

## Future improvements

- Real-photo coverage is partial: the OMRChecker scans are community-contributed and only some
  layouts are represented.
- Multi-column and non-rectangular layouts are not supported by the current description format.
- Faint pencil marks under uneven lighting remain the weakest case.

## References

- OMRChecker sample sheets, MIT repository licence: https://github.com/Udayraj123/OMRChecker
- Download list and base URL for each real photograph: `evaluation/fetch_real_photos.py`
- Per-photograph verdicts and notes: `evaluation/real_photo_labels.json`
- Dataset sources: `docs/dataset_sources.md`

# Repository Audit Report: Computer Vision Projects Portfolio

Repository: https://github.com/mahmoudelsalmy/Computer-Vision-Projects
Audit date: 20 December 2026
Audited commit: `main` at `0a949c1` (7 commits on `main`)
Also inspected: branch `feat/01-document-scanner-codex` at `454f9e8` (5 commits ahead of `main`) and its open pull request #1

This audit is read-only. No project source file, requirement file, test or README was modified to produce it. It covers the state of the repository before any implementation work beyond project 01.

## 1. Method

The audit was carried out by cloning the repository and reading every tracked file in the 18 project directories, then running checks rather than inferring behaviour from directory names or README text alone.

Checks performed:

1. Read `README.md`, `docs/methodology.md`, `src/main.py` and `requirements.txt` for all 18 projects.
2. Counted source lines, test files, data files and requirement entries per project.
3. Imported each `src/main.py` in a clean Python 3.10.12 environment with `opencv-python-headless` 5.1.0 and `numpy` 2.2.6, recording which projects import cleanly and which fail on a missing dependency.
4. Ran the existing test suite of project 01 on the audited commit and on the feature branch.
5. Ran project 04's default command against a synthetic coin image to observe its first-run behaviour.
6. Ran `pip install --dry-run -r` against a project `requirements.txt` to observe how it is parsed.
7. Compared each implemented stage in `src/main.py` against the "Required pipeline" section of the same project's README.

No dataset was downloaded. No algorithm was evaluated on real data. Where this report states that something is missing, that means it is absent from the repository, not that it was judged to be of low quality.

## 2. Repository status summary

The repository contains 18 project directories in three tiers, a `README.md` inside each tier directory, a root `README.md` and a root `.gitignore`. Every project directory has the same layout: `README.md`, `docs/methodology.md`, `src/main.py`, `requirements.txt`, `data/input/` and `data/output/`, with a `.gitkeep` file in each data directory (36 `.gitkeep` files in total).

| # | Project | Tier | `src/main.py` lines (main) | Test files | Data files | `requirements.txt` |
|---|---|---|---|---|---|---|
| 01 | Automatic Document ID Scanner | 1 | 165 | 1 | 0 | malformed |
| 02 | Ring-Road Lane and Vehicle-Edge Detector | 1 | 26 | 0 | 0 | malformed |
| 03 | Landmark Campus Panorama Stitcher | 1 | 15 | 0 | 0 | malformed |
| 04 | Egyptian Currency Coin Counter and Sorter | 1 | 17 | 0 | 0 | malformed |
| 05 | Automated Bubble Sheet Exam Grader | 1 | 19 | 0 | 0 | malformed |
| 06 | Sports Court Line Detector and Top-Down Tactical View | 1 | 13 | 0 | 0 | malformed |
| 07 | Smart Parking Occupancy Counter | 2 | 17 | 0 | 0 | malformed |
| 08 | Photogrammetric Fruit and Produce Sizer | 2 | 14 | 0 | 0 | malformed |
| 09 | Pilgrim ID and Luggage Tag Rectifier | 2 | 11 | 0 | 0 | malformed |
| 10 | Multi-Exposure HDR Fusion | 2 | 9 | 0 | 0 | malformed |
| 11 | Build Your Own ISP Demo | 2 | 10 | 0 | 0 | malformed |
| 12 | AR Museum and Campus Exhibit Guide | 2 | 18 | 0 | 0 | malformed |
| 13 | Egyptian Crop Leaf Disease Classifier | 3 | 18 | 0 | 0 | malformed |
| 14 | Arabic OCR Character and Word Classifier | 3 | 13 | 0 | 0 | malformed |
| 15 | Deepfake Face-Swap Frame Detector | 3 | 15 | 0 | 0 | malformed |
| 16 | Cairo Junction Vehicle Counter and Classifier | 3 | 21 | 0 | 0 | malformed |
| 17 | Hajj and Umrah Crowd Density Estimator | 3 | 11 | 0 | 0 | malformed |
| 18 | Medical Imaging Screening Classifier | 3 | 18 | 0 | 0 | malformed |

Summary:

- All 18 projects contain a working code baseline. None is an empty scaffold.
- 17 of 18 are compressed implementations of 9 to 26 lines. Project 01 is the only one with a substantial, modular implementation.
- Only project 01 has tests: 3 tests on `main`, 25 tests on `feat/01-document-scanner-codex`.
- Zero data files exist in any `data/` directory. No project has a dataset, a sample input or a recorded result.
- No project has a completed evaluation. No accuracy figure, runtime measurement or output image is committed anywhere in the repository.
- There is no CI workflow, no license file, and no shared tooling.

## 3. Repository-wide findings

These are defects that affect the whole repository and must be resolved before project-level work can be verified.

### R1. All 18 `requirements.txt` files are malformed on `main` (blocking)

Each file is a single physical line containing the two characters `\` and `n` where line breaks belong. `wc -l` returns 0 for all 18 files.

Observed effect:

```
$ python3 -m pip install --dry-run --no-deps -r requirements.txt
ERROR: Invalid requirement: 'opencv-contrib-python\nnumpy\nmatplotlib\n' (from line 1 of requirements.txt)
```

So no project can be installed from its own instructions. Project 01 is already fixed on `feat/01-document-scanner-codex`, where the file is three proper lines.

### R2. The root `.gitignore` has the same defect and is inert

`.gitignore` is also a single line with literal `\n` sequences, so none of its patterns match anything. `data/input/*`, `data/output/*`, `*.pth`, `*.pt`, `*.onnx` and `*.mp4` are not ignored. This is a live risk: once projects start producing outputs and model weights, they can be committed by accident. The defect is identical on `main` and on the feature branch.

### R3. No tests outside project 01

17 projects have no test directory and no test file. There is no test runner configuration, no fixture convention and no shared test helper.

### R4. No dataset or sample data anywhere

There are no non-`.gitkeep` files under any `data/` directory. Every project's README describes data requirements, but none of that data has been collected, and no download or preparation procedure has been written down beyond a one-line description.

### R5. No continuous integration

There is no `.github/` directory. Nothing checks that a project installs, imports or runs after a change. The import check in section 4 was run by hand for this audit and is the check a smoke workflow should automate.

### R6. No license file

The repository has no `LICENSE` file, so the terms under which the code may be reused are unstated. This matters for a portfolio that will reference third-party datasets.

### R7. Project 04 fails on its first run (blocking for that project)

`src/main.py` defaults `--config` to `data/coin_sizes.json`, and that file does not exist. Observed:

```
FileNotFoundError: [Errno 2] No such file or directory: 'data/coin_sizes.json'
```

The failure occurs before any output is written, so the project produces nothing at all as documented. The file also has to contain verified coin diameters and tolerances, which is a data task, not only a missing-file fix.

## 4. Verification evidence

Environment used for the execution checks: Python 3.10.12, `opencv-python-headless` 5.1.0, `numpy` 2.2.6, `pytest` 9.2.0.

Import check, one project at a time, from inside each project directory:

```
01 OK      02 OK      03 OK      04 OK      05 OK      06 OK
07 OK      08 OK      09 OK      10 OK      11 OK      12 OK
13 ModuleNotFoundError: No module named 'torch'
14 OK      15 OK      16 OK      17 OK
18 ModuleNotFoundError: No module named 'torch'
```

16 of 18 projects import cleanly with only OpenCV and NumPy installed. Projects 13 and 18 declare `torch` and `torchvision` in their requirements and need them before they can be imported, which is expected but currently unverified because those dependencies were not installed in the check environment.

Project 01 test suite, audited commit:

```
$ python3 -m pytest -q
...                                                                      [100%]
3 passed in 0.18s
```

Project 01 test suite, feature branch:

```
$ python3 -m pytest -q
.........................                                                [100%]
25 passed in 0.33s
```

These tests are synthetic: they generate their own inputs in code. They show the pipeline handles valid and malformed inputs without crashing. They do not measure accuracy on real documents, and they do not support any claim about scan quality.

Requirement file line counts on `main`:

```
01..18: wc -l = 0 for every project
```

Data directory contents:

```
$ find TIER_* -path "*/data/*" -type f ! -name ".gitkeep" | wc -l
0
```

## 5. Per-project gap analysis

Each entry states what the README asks for, what the code actually implements, and what is missing. "Missing" lists work required before the project can meet the completion standard in the directive.

### 01. Automatic Document ID Scanner (Tier 1)

- Required pipeline: boundary detection, four-point perspective correction, contrast enhancement, black-and-white output.
- Present: blur, Canny edges, contour approximation, convex quadrilateral selection, homography warp, LAB/CLAHE enhancement, adaptive threshold output, manual corner fallback, debug previews. The feature branch adds input validation, write-failure handling and a 25-test suite.
- Missing: a real dataset of document photographs; measured detection success rate, corner accuracy and output quality; runtime measurement; committed output images; resolution of the open review findings on PR #1.
- Notes: the only project with a genuine implementation. README and methodology were updated on the feature branch to match the code.

### 02. Ring-Road Lane and Vehicle-Edge Detector (Tier 1)

- Required pipeline: grayscale and blur, Canny, trapezoidal ROI, HoughLinesP, slope-based left and right line fit.
- Present: all five stages, plus `cv2.fitLine` per side and a video writer.
- Missing: tests; day and night evaluation; the lane-departure warning listed as a stretch goal; temporal smoothing across frames; any output video committed.
- Notes: `matplotlib` is declared as a dependency but not imported.

### 03. Landmark Campus Panorama Stitcher (Tier 1)

- Required pipeline: ORB features, descriptor matching with ratio test, RANSAC homography, warp and blend.
- Present: ORB with 5000 features, brute-force Hamming matching with a 0.75 ratio test, RANSAC homography, canvas sizing from projected corners, warp.
- Missing: blending. The second image is pasted into the canvas by direct assignment, so the seam is unblended; more than two input images; tests; any sample photo series.
- Notes: the README asks for "warp and blend" and only warp is implemented.

### 04. Egyptian Currency Coin Counter and Sorter (Tier 1)

- Required pipeline: blur, HoughCircles, radius calibration, denomination bins, total.
- Present: median blur, HoughCircles, diameter to denomination matching with tolerance, total, annotated output image, JSON report.
- Missing: `data/coin_sizes.json`, without which the project cannot run at all (see R7); verified Egyptian coin diameters and tolerances; automatic scale calibration, since `--mm-per-pixel` is a manual argument; tests; any coin photograph.
- Notes: the only project that currently fails on first run.

### 05. Automated Bubble Sheet Exam Grader (Tier 1)

- Required pipeline: perspective rectification, adaptive threshold, bubble-region scoring, answer-key comparison.
- Present: adaptive threshold, fixed-grid bubble scoring with an ambiguity check, answer-key comparison, manual-review flagging.
- Missing: perspective rectification, which the README requires and the code does not do; automatic grid detection, since the grid origin, cell size, question count and choice count are passed as a hand-measured JSON argument; tests; the 10 to 20 filled sample sheets the README calls for.
- Notes: without rectification the grader only works on already-frontal, already-aligned scans, which contradicts the stated objective.

### 06. Sports Court Line Detector and Top-Down Tactical View (Tier 1)

- Required pipeline: color and edge segmentation, Hough lines, calibrated court correspondences, homography.
- Present: homography from four supplied corner points, a HoughLinesP line overlay function.
- Missing: automatic court detection, since the four corners are a required command-line argument; the line overlay function is defined but never called by the entry point; tests; court photographs.

### 07. Smart Parking Occupancy Counter (Tier 2)

- Required pipeline: bay ROIs, background or edge-density features, per-bay classification, temporal smoothing.
- Present: polygon ROIs from a JSON file, Canny edge density per bay, threshold classification, annotated frames.
- Missing: temporal smoothing, which the README requires and the code does not do; an output video, since frames are analysed and discarded and only the last frame's result is printed; tests; parking-lot footage; per-bay ground truth.
- Notes: no accuracy figure can exist without ground truth for each bay.

### 08. Photogrammetric Fruit and Produce Sizer (Tier 2)

- Required pipeline: camera and plane calibration, segmentation, reference scale, real-world size estimate.
- Present: HSV segmentation, morphological opening, `minAreaRect` measurement, scale from a supplied reference width in millimetres and pixels.
- Missing: reference-object detection, since both reference values are manual arguments; camera calibration; tests; a calibrated photograph; output visualization.
- Notes: the README asks for calibration, and the implementation is a manual scale factor.

### 09. Pilgrim ID and Luggage Tag Rectifier (Tier 2)

- Required pipeline: four-corner homography, white balance, CLAHE local contrast, optional OCR.
- Present: LAB/CLAHE local contrast, gray-world white balance, image output.
- Missing: the four-corner homography that the README lists first; OCR; tests; any sample image; a documented privacy approach for tag imagery beyond the README warning.
- Notes: the implemented stages are two of the four required ones.

### 10. Multi-Exposure HDR Fusion (Tier 2)

- Required pipeline: exposure bracket, Debevec response and merge, tone mapping.
- Present: Debevec merge, Reinhard tone mapping, image output.
- Missing: exposure times read from EXIF, since they are hardcoded to 1/16, 1/4 and 1.0 for three inputs and geometrically spaced otherwise; exposure alignment; ghost removal; tests; bracketed test images.
- Notes: hardcoded exposure times produce a wrong response curve for any bracket that was not shot at those values.

### 11. Build Your Own ISP Demo (Tier 2)

- Required pipeline: Bayer input, demosaic, white balance, gamma correction.
- Present: Bayer demosaic for four patterns, gray-world white balance, gamma 2.2, image output.
- Missing: the interactive UI that the README's objective names; tests; RAW or simulated Bayer sample data.
- Notes: the pipeline stages are present, the demonstration interface is not.

### 12. AR Museum and Campus Exhibit Guide (Tier 2)

- Required pipeline: camera calibration, ArUco detection, solvePnP pose, anchored overlay.
- Present: ArUco 4x4 dictionary detection, marker outline drawing, marker ID label, video writer.
- Missing: `solvePnP` pose estimation; the anchored overlay that depends on pose; camera calibration; tests; printed markers and a calibration recording.
- Notes: the `marker_length` parameter exists but is unused, because nothing computes pose.

### 13. Egyptian Crop Leaf Disease Classifier (Tier 3)

- Required pipeline: color and texture features with a kNN baseline, pretrained CNN fine-tuning, accuracy comparison.
- Present: MobileNetV3-Small fine-tuning with a replaced classifier head, 5 epochs by default, train loss printed, checkpoint saved.
- Missing: the kNN baseline that the README requires for comparison; train, validation and test splits, since `ImageFolder` is used with a single shuffled loader and no held-out set; accuracy, precision, recall and confusion matrix; tests; dataset selection and licence verification; committed results.
- Notes: the only reported number would be training loss, which is not an evaluation metric.

### 14. Arabic OCR Character and Word Classifier (Tier 3)

- Required pipeline: binarization and connected components, character crops, CNN classifier.
- Present: Otsu binarization, connected-component extraction, area filtering, left-to-right sorting of crops.
- Missing: the classifier. No model, no training loop and no evaluation exist; only segmentation is implemented. Also missing: tests, dataset selection (AHCD or Hijja), class mapping, and any recognition metric.
- Notes: the stated objective, classifying characters, is not implemented.

### 15. Deepfake Face-Swap Frame Detector (Tier 3)

- Required pipeline: face crop, transfer-learned CNN, frame prediction, video-level majority vote.
- Present: Haar cascade face extraction every fifth frame, 224x224 crops written to disk.
- Missing: the classifier; frame-level prediction; video-level aggregation; tests; dataset access. FaceForensics++ requires an access agreement, so this project may be blocked on licensing rather than on engineering.
- Notes: the objective, detecting manipulation, is not implemented. Only the data preparation stage exists.

### 16. Cairo Junction Vehicle Counter and Classifier (Tier 3)

- Required pipeline: MOG2 foreground detection, morphology, tracking and line crossing, CNN crop classification.
- Present: MOG2 background subtraction, morphological opening and dilation, contour filtering, centroid set per frame, a line-crossing counter, annotated video output.
- Missing: a real tracker, since the crossing test compares centroid sets between consecutive frames with no identity assignment and will overcount; vehicle classification; tests; traffic footage and labelled crops; accuracy measurement against a hand count.
- Notes: the printed count is explicitly labelled approximate in the code, which is honest but is not a result.

### 17. Hajj and Umrah Crowd Density Estimator (Tier 3)

- Required pipeline: classical edge and texture baseline, head or blob or CNN density model, heat map and temporal trend.
- Present: Canny edge density, Gaussian smoothing, jet color map overlay, mean density score, and an explicit in-code and printed disclaimer that the output is not a crowd count.
- Missing: any crowd-counting model; head detection; temporal trend; tests; a public crowd-counting dataset such as ShanghaiTech, whose licence terms need checking; validation against annotated counts.
- Notes: the project does not currently estimate crowd density. It visualizes edge density, and says so.

### 18. Medical Imaging Screening Classifier (Tier 3)

- Required pipeline: transfer-learned CNN, held-out evaluation, confusion matrix, precision and recall, calibration.
- Present: ResNet18 fine-tuning with a replaced fully connected layer, 5 epochs by default, train loss printed, checkpoint saved, and a research-only disclaimer in the source.
- Missing: held-out evaluation; confusion matrix, precision, recall and calibration; patient-level splitting; imbalance handling, which the README's objective names; tests; dataset selection (APTOS 2019 or a chest X-ray dataset) with licence verification.
- Notes: as with 13, the only produced number is training loss. A medical screening claim requires the evaluation that is absent here.

## 6. Dependency-aware roadmap

Projects stay isolated. No shared library is introduced between them. The only shared infrastructure is repository-level: requirement files, the ignore file, a CI smoke workflow and a license. Each project keeps its own virtual environment, its own data directory and its own tests.

### Phase 0: repository unblock

Purpose: make all 18 projects installable and verifiable at once, so that later work has a baseline that can be checked.

1. Rewrite all 18 `requirements.txt` files with real line breaks. Project 01 is already done on its branch; the other 17 need the same fix, and 13 and 18 also need `torch` and `torchvision` version pins.
2. Rewrite the root `.gitignore` with real line breaks, and confirm the intended rules actually match: data inputs and outputs, virtual environments, model weights and video outputs.
3. Add a CI smoke workflow with a matrix over the 18 project directories: install the project's requirements, then import `src/main.py`. Projects 13 and 18 need a separate job because of the size of the PyTorch install, or a documented exclusion until they have real data.
4. Add a `LICENSE` file. The license type is the repository owner's decision.
5. Add `data/coin_sizes.json` for project 04 with verified coin dimensions and tolerances, or change the default to fail with an explanatory message that names the required file.
6. Add a short root-level section describing how a project is run and verified, consistent with the per-project READMEs.

Exit criteria: a fresh clone can install and import every project that does not require PyTorch, and CI reports that on every pull request.

### Phase 1: Tier 1, projects 01 to 06

No model training is involved. Data can be captured locally, drawn synthetically where synthetic data is appropriate, or taken from a small licensed sample. This phase produces the first real evaluation numbers.

Order and dependencies: 01 is nearly done and only needs data and metrics, so it finishes first and establishes the evaluation and documentation pattern the others follow. 02 and 03 are independent of each other and can run in parallel. 04 depends on the coin configuration data from Phase 0. 05 and 06 both depend on a perspective transform already implemented in their own code and have no dependency on other projects.

### Phase 2: Tier 2, projects 07 to 12

Order and dependencies: 07 needs video with fixed camera and per-bay ground truth, and is the slowest to prepare. 08, 10 and 11 are single-image pipelines and are quick. 09 needs a privacy decision about tag imagery before any data collection. 12 needs printed markers and a camera calibration run, so it depends on physical preparation rather than on another project.

### Phase 3: Tier 3, projects 13 to 18

Every project in this phase needs a dataset with a licence that has to be verified before download, and four of the six need model training.

Order and dependencies: 13 and 14 use public character and leaf datasets that are usually available on request or by direct download; they come first. 16 and 17 need crowd and traffic data with research-only terms that must be checked. 15 and 18 are the highest risk: FaceForensics++ requires an access agreement and a signed terms of use, and medical imaging datasets carry both licence terms and ethical constraints. If access is refused, these two projects stay at their current stage and the limitation is documented, rather than being replaced with a proxy dataset that would not support the stated objective.

## 7. First implementation tasks, prioritized

P0 tasks are repository-level and unblock everything else. P1 tasks start real project work.

1. P0: fix the 17 remaining `requirements.txt` files and confirm `pip install -r` succeeds for each.
2. P0: fix the root `.gitignore` and verify that generated outputs and weights are actually ignored.
3. P0: add the CI smoke workflow that installs and imports each project.
4. P0: add a `LICENSE` file, pending the owner's choice of license.
5. P0: add `data/coin_sizes.json` for project 04 with verified Egyptian coin diameters and tolerances.
6. P1: project 01, collect a small document image set, define the detection success and corner accuracy metrics, record runtimes, commit output examples, and resolve the open review findings on PR #1.
7. P1: project 02, add tests for the lane fitting and the ROI mask, then record a day and a night clip and report detection results per condition.
8. P1: project 03, add multi-band or feather blending at the seam, support more than two inputs, and add tests.
9. P1: project 05, implement the perspective rectification stage the README requires, then move the grid from a hand-measured argument to a detected template.
10. P1: project 06, add automatic court corner detection so that the manual corner argument becomes a fallback, and call the existing line overlay from the entry point.
11. P2: projects 07 to 12, in the order given in Phase 2, each with tests, one measured result and committed output examples.
12. P3: projects 13 to 18, dataset licence verification first, then implementation gaps, then evaluation.

## 8. Limitations of this audit

- The audit is static for 17 projects. It reads code and runs imports and one failing command; it does not execute the 17 pipelines end to end, because none of them has input data.
- The import check covers only the dependencies installed for the check. Projects 13 and 18 were not import-verified with PyTorch.
- No accuracy, runtime or quality number exists for any project, so this report cannot compare projects by performance.
- Dataset candidates named in this report come from each project's own README. Their licences, size, access requirements and suitability have not been verified yet; that verification is itself a task in Phase 3.
- Test results quoted for project 01 are from synthetic tests only, and synthetic tests do not establish accuracy on real inputs.
- The gap analysis judges implementation against each project's stated "Required pipeline". A project could meet its README and still be a weak portfolio piece, or exceed it in a way not captured here; this report does not attempt that judgement.

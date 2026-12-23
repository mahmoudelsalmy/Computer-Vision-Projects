# Computer Vision Projects Portfolio

> **[Browse the complete visual results gallery for all 18 projects →](RESULTS.md)**
> **[Read the real-dataset source, licence and suitability audit →](DATASET_SOURCE_AUDIT.md)**

Eighteen standalone computer vision projects, each with its own code, tests, measured results and README. The projects are the briefs from the CSE381/CSE5635 Computer Vision Capstone & Portfolio Project Catalog, implemented and evaluated one at a time.

Every number in a project README was produced by a script in that project on the data that README names. Several of those numbers are poor, and they are published as they are.

## Layout

```
TIER_1_FOUNDATIONAL/   classical image processing and geometry         (01-06)
TIER_2_INTERMEDIATE/   calibration, tracking, ISP, HDR, marker-based AR (07-12)
TIER_3_ADVANCED/       machine learning and deep learning                (13-18)
```

| # | Project | What it does |
|---|---|---|
| 01 | Automatic Document and ID Scanner | Finds a photographed page, rectifies its perspective, writes enhanced colour and black-and-white scans |
| 02 | Ring-Road Lane and Vehicle-Edge Detector | Lane markings and vehicle boxes from classical edge geometry, plus a HOG + SVM baseline on the same frames |
| 03 | Landmark and Campus Panorama Stitcher | ORB + RANSAC homographies chained across N views, with feathering and multi-band blending |
| 04 | Egyptian Currency Coin Counter and Sorter | Detects coins, measures diameter against a calibrated scale, assigns a denomination and totals the value |
| 05 | Automated Bubble-Sheet Exam Grader | Rectifies an answer sheet, locates the bubble grid from the same description that renders the sheet, and grades it |
| 06 | Sports Court Line Detector and Top-Down View | Finds the court from the painted lines and warps the frame to the court's true proportions |
| 07 | Smart Parking Occupancy Counter | Per-bay handcrafted features, a fitted linear score and temporal smoothing, evaluated on PKLot |
| 08 | Photogrammetric Fruit and Produce Sizer | Plane-homography calibration from a printed marker, so item size is measured on the ground plane |
| 09 | Pilgrim ID and Luggage Tag Rectifier | Four-corner rectification and illumination correction for tag images |
| 10 | Multi-Exposure HDR Fusion | Fuses a bracket using real exposure times and measures the result against a known radiance map |
| 11 | Build Your Own ISP Demo | An inspectable ISP: black level, demosaic, white balance, colour correction, gamma, each measured |
| 12 | AR Museum and Campus Exhibit Guide | Marker calibration, plane pose estimation and an overlay anchored to that pose |
| 13 | Egyptian Crop Leaf Disease Classifier | Classical features against transfer learning on PlantVillage, with lighting and background stress sets |
| 14 | Arabic OCR Character and Word Classifier | A character CNN on AHCD plus an end-to-end segmentation-and-recognition check |
| 15 | Deepfake Face-Swap Frame Detector | A frame classifier trained on one manipulation family and tested on the families it never saw |
| 16 | Cairo Junction Vehicle Counter and Classifier | Background subtraction, tracking, projected line crossings and vehicle classification |
| 17 | Hajj and Umrah Crowd Density Estimator | A density-map regressor benchmarked against a from-scratch model, an edge baseline and a constant |
| 18 | Medical Imaging Screening Classifier | A pneumonia classifier on a patient-grouped split, with calibration and an explicit non-diagnostic warning |

## Setup

Verified on Python 3.10.12. Each project keeps its own `requirements.txt`, so you install
only what the project you want needs; `docs/dependencies.md` records the dependency families,
the pinning conventions and the clean-install results for all 18 projects.

Python 3.10 or newer. Each project is self-contained: install its own requirements.

```bash
cd TIER_1_FOUNDATIONAL/04_Egyptian_Currency_Coin_Counter_Sorter
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Projects that train a model need more disk and time than the rest: 13, 14, 15, 17 and 18 install PyTorch, and 17 and 18 download datasets of 0.1-2.5 GB.

### Dependencies

Every `requirements.txt` asks for the same OpenCV package, within one bounded range:

```
opencv-contrib-python>=5.1,<5.2
```

No project installs `opencv-python` alongside it. Both packages provide the `cv2` module and installing the two together is undefined behaviour, so the repository standardises on `opencv-contrib-python`, the superset, which the projects that use ArUco and the contrib trackers need anyway.

The range is bounded because all eighteen suites were run against it on a clean install, and two of them are sensitive to the exact release:

- Project 05 compares its committed `assets/answer_sheet_template.png` against a fresh render. OpenCV 4.13 and 4.14 antialias that drawing differently from 5.1, by a mean of 0.97 of one grey level, which fails `test_committed_template_matches_the_renderer`. The committed asset is a 5.1 render, so 5.1 is the version that reproduces it.
- Project 12 calibrates through `cv2.calibrateCamera`, which takes object and image points as `Point3f` and `Point2f`. The 4.13 and 4.14 bindings enforce that type and raise `objectPoints should contain vector of vectors of points of type Point3f`; the project now builds those arrays in single precision, so it passes on 4.13, 4.14 and 5.1 alike.

NumPy is bounded below at 2.0 because OpenCV 5.1 requires NumPy 2 on Python 3.9 and newer; the suites pass on 2.0 and on 2.2. Matplotlib, Pillow, SciPy, scikit-learn and PyTorch are unpinned apart from the floors each project already declared, because no suite asserts on their version-specific output.

## Run a project

Each project README has the exact commands, inputs and outputs. The shape is the same everywhere:

```bash
python src/main.py <input>        # where the project has a CLI entry point
python scripts/benchmark.py       # reproduce the numbers in the README
```

## Run a project's tests

```bash
cd <project directory>
python -m pytest -q tests
```

The suites build their own synthetic inputs, so they run without any downloaded data.

## Data

No dataset is committed to this repository. Each project that needs one downloads it through a script in that project (`scripts/fetch_*.py`, `src/fetch_data.py` or `evaluation/fetch_real_photos.py`) and states the source, the licence and what is not redistributed. `data/input/` and `data/output/` are ignored.

Where a source restricts use, the project says so and follows the stricter term: the ShanghaiTech crowd data and the chest X-ray data are research-only, UTKFace has no open licence, and the HPatches source photographs are not redistributed here (only the derived panoramas are). Two projects deliberately ship no third-party imagery of people: 05 keeps community answer-sheet scans behind an explicit opt-in download because the scans can carry student identifiers, and 16 pixelates its example frame because it is operational CCTV.

## Reading the results

- Results are measured on the data named in each README, by that project's own script, with the command and seed recorded.
- Synthetic benchmarks have exact ground truth and no real-world content; they are labelled as synthetic.
- Several projects are weak on real footage and say so: 02 finds fewer than one real vehicle in ten, 06 lands 12 of 44 real detections within 8 px, 07 loses 5-7 accuracy points across cameras, and 13 drops from 0.92 to 0.77 when the background changes.
- Nothing here is a product claim. Project 18 is explicitly not a diagnostic device, and no project has been validated outside its own benchmark.

## Licence

The code and documentation in this repository are MIT licensed; see `LICENSE`. Datasets are not covered by that licence and are not redistributed here. Third-party images that remain in the repository are derived figures, and each project README states what was removed and why.

## Status

`PROJECT_TRACKER.md` records the state of every project: merge commit, test count, what backs each benchmark, dataset and licence status, and the limitation that matters.

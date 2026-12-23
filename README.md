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

| # | Project | What it does | Main technology | Dataset | Implementation status | Docs |
|---|---|---|---|---|---|---|
| 01 | Automatic Document and ID Scanner | Finds a photographed page, rectifies it and writes enhanced scans | Classical geometry: Canny, contours, quad ranking, homography | SmartDoc 2015 Challenge 1 (CC BY 4.0) | COMPLETE AND VERIFIED | [README](TIER_1_FOUNDATIONAL/01_Automatic_Document_ID_Scanner/README.md) |
| 02 | Ring-Road Lane and Vehicle-Edge Detector | Lane markings and vehicle edges, plus a HOG + SVM baseline | Classical edge geometry; HOG + linear SVM | KITTI (no account needed for the archives) and synthetic frames | IMPLEMENTED, REAL-DATA EVALUATION THIN | [README](TIER_1_FOUNDATIONAL/02_Ring_Road_Lane_Vehicle_Edge_Detector/README.md) |
| 03 | Landmark and Campus Panorama Stitcher | Chains homographies across N views with feather and multi-band blending | ORB/SIFT matching, RANSAC, homography chaining | HPatches (MIT) and rendered scenes | COMPLETE AND VERIFIED | [README](TIER_1_FOUNDATIONAL/03_Landmark_Campus_Panorama_Stitcher/README.md) |
| 04 | Egyptian Currency Coin Counter and Sorter | Detects coins, measures diameter against a scale and totals the value | Hough circles, sub-pixel circle fit, diameter assignment | Two Kaggle Egyptian coin sets | IMPLEMENTED, PUBLIC-PHOTO ACCURACY WEAK | [README](TIER_1_FOUNDATIONAL/04_Egyptian_Currency_Coin_Counter_Sorter/README.md) |
| 05 | Automated Bubble-Sheet Exam Grader | Rectifies a sheet and grades it from the same description that renders it | Perspective rectification, bubble detection, template rendering | OMRChecker sample scans and rendered sheets | IMPLEMENTED, REAL-PHOTO COVERAGE PARTIAL | [README](TIER_1_FOUNDATIONAL/05_Automated_Bubble_Sheet_Exam_Grader/README.md) |
| 06 | Sports Court Line Detector and Top-Down View | Finds the court from painted lines and warps to true proportions | Line extraction, court-model scoring, homography | Kaggle tennis keypoint frames (CDLA-Permissive-1.0) | PARTIALLY COMPLETE | [README](TIER_1_FOUNDATIONAL/06_Sports_Court_Line_Detector_Top_Down_Tactical_View/README.md) |
| 07 | Smart Parking Occupancy Counter | Per-bay occupancy with temporal smoothing | Handcrafted features, fitted linear score, smoothing | PKLot | COMPLETE AND VERIFIED | [README](TIER_2_INTERMEDIATE/07_Smart_Parking_Occupancy_Counter/README.md) |
| 08 | Photogrammetric Fruit and Produce Sizer | Measures item size on the ground plane from a printed marker | Plane homography from a marker, scale recovery | Synthetic sample only; no licensed real set | PARTIALLY COMPLETE | [README](TIER_2_INTERMEDIATE/08_Photogrammetric_Fruit_Produce_Sizer/README.md) |
| 09 | Pilgrim ID and Luggage Tag Rectifier | Four-corner rectification and illumination correction for tag images | Corner detection, homography, illumination normalisation | CORD v2 receipts (proxy) and rendered scenes | IMPLEMENTED, PROXY REAL DATA | [README](TIER_2_INTERMEDIATE/09_Pilgrim_ID_Luggage_Tag_Rectifier/README.md) |
| 10 | Multi-Exposure HDR Fusion | Fuses a bracket from real exposure times and measures against known radiance | Exposure fusion, radiance recovery, tone mapping | Synthetic brackets with a camera model | IMPLEMENTED, SYNTHETIC BY DESIGN | [README](TIER_2_INTERMEDIATE/10_Multi_Exposure_HDR_Fusion/README.md) |
| 11 | Build Your Own ISP Demo | An inspectable ISP with every stage measured | Black level, demosaic, white balance, colour correction, gamma | Synthetic scene with known ground truth | IMPLEMENTED, SYNTHETIC BY DESIGN | [README](TIER_2_INTERMEDIATE/11_Build_Your_Own_ISP_Demo/README.md) |
| 12 | AR Museum and Campus Exhibit Guide | Marker calibration and an overlay anchored to the plane pose | AprilTag detection, PnP pose, plane homography | AprilTag images (BSD-2) and five real photographs | IMPLEMENTED, SMALL REAL SAMPLE | [README](TIER_2_INTERMEDIATE/12_AR_Museum_Campus_Exhibit_Guide/README.md) |
| 13 | Egyptian Crop Leaf Disease Classifier | 38-class PlantVillage benchmark plus a real Egyptian field benchmark | Transfer learning (MobileNetV3), classical baselines, flip TTA | PlantVillage (CC BY-SA 3.0) and EgyPLI (CC BY 4.0) | COMPLETE AND VERIFIED (species task) | [README](TIER_3_ADVANCED/13_Egyptian_Crop_Leaf_Disease_Classifier/README.md) |
| 14 | Arabic OCR Character and Word Classifier | Character CNN on AHCD plus an end-to-end line check | CNN classifier, segmentation, line recognition | AHCD (ODbL 1.0 + DbCL 1.0) | COMPLETE AND VERIFIED | [README](TIER_3_ADVANCED/14_Arabic_OCR_Character_Word_Classifier/README.md) |
| 15 | Deepfake Face-Swap Frame Detector | Frame classifier trained on one manipulation family, tested on unseen families | CNN frame classifier, synthetic manipulation generation | UTKFace (research-only, no open licence; the mirror downloads without an account) | IMPLEMENTED, RUNS ON RESEARCH-ONLY DATA | [README](TIER_3_ADVANCED/15_Deepfake_Face_Swap_Frame_Detector/README.md) |
| 16 | Cairo Junction Vehicle Counter and Classifier | Counts vehicles across a junction camera with classification | Background subtraction, tracking, line crossings, classification | BMD-45 (CC BY 4.0) | COMPLETE AND VERIFIED | [README](TIER_3_ADVANCED/16_Cairo_Junction_Vehicle_Counter_Classifier/README.md) |
| 17 | Hajj and Umrah Crowd Density Estimator | Density-map regression benchmarked against three baselines | MobileNetV3 density regressor, density maps, tiling | ShanghaiTech part A (academic use) | COMPLETE AND VERIFIED | [README](TIER_3_ADVANCED/17_Hajj_Umrah_Crowd_Density_Estimator/README.md) |
| 18 | Medical Imaging Screening Classifier | Pneumonia screening with calibration and an explicit non-diagnostic warning | ResNet18 transfer learning, threshold selection, calibration | Kermany chest X-ray set | COMPLETE AND VERIFIED | [README](TIER_3_ADVANCED/18_Medical_Imaging_Screening_Classifier/README.md) |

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

No dataset is committed to this repository. Each project that needs one downloads it through a script in that project (`scripts/fetch_*.py`, `src/fetch_data.py` or `evaluation/fetch_*.py`) and states the source, the licence and what is not redistributed. `data/input/` and `data/output/` are ignored.

Where a source restricts use, the project says so and follows the stricter term: the ShanghaiTech crowd data and the chest X-ray data are research-only, UTKFace has no open licence, and the HPatches source photographs are not redistributed here (only the derived panoramas are). Two projects deliberately ship no third-party imagery of people: 05 keeps community answer-sheet scans behind an explicit opt-in download because the scans can carry student identifiers, and 16 pixelates its example frame because it is operational CCTV.

## Reading the results

- Results are measured on the data named in each README, by that project's own script, with the command and seed recorded.
- Synthetic benchmarks have exact ground truth and no real-world content; they are labelled as synthetic.
- Several projects are weak on real footage and say so: 02 finds fewer than one real vehicle in ten, 06 lands 12 of 44 real detections within 8 px, 07 loses 5-7 accuracy points across cameras, and 13 drops from 0.92 to 0.77 when the background changes.
- Nothing here is a product claim. Project 18 is explicitly not a diagnostic device, and no project has been validated outside its own benchmark.

## Licence

The code and documentation in this repository are MIT licensed; see `LICENSE`. Datasets are not covered by that licence and are not redistributed here. Third-party images that remain in the repository are derived figures, and each project README states what was removed and why.

## Status

`PROJECT_COMPLETION_REPORT.md` is the current state of every project: what runs on what data, the measured result, the tests, and what is blocked. `PROJECT_TRACKER.md` keeps the per-merge record behind it.

Statuses in the table above mean:

- **COMPLETE AND VERIFIED** - real data, a measured result on a held-out split, tests that pass on a fresh clone.
- **IMPLEMENTED** - the pipeline runs end to end, but the real-data evaluation is thin, partial or a documented proxy.
- **PARTIALLY COMPLETE** - a core part of the stated task does not work, or there is no real-data evidence.
- **BLOCKED BY EXTERNAL DATA** - cannot run end to end without data this repository cannot obtain under its licence.

Every project also carries `docs/dataset_sources.md` with its dataset source, licence, size, fetch command and limitations.

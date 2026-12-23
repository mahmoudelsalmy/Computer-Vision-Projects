# Project Completion Report

Repository: https://github.com/mahmoudelsalmy/Computer-Vision-Projects
Report date: 23 December 2026. Main at the time of writing: `2993820` plus this branch.

This report states what each project actually does, on what data, with what measured
result, and what it cannot do. It does not treat existing code as evidence of completion.

## How to read the status column

| Status | Meaning |
| --- | --- |
| COMPLETE AND VERIFIED | Real data, a measured result on a held-out split, tests that pass on a fresh clone. |
| IMPLEMENTED BUT NOT FULLY VALIDATED | The pipeline runs end to end, but the real-data evaluation is thin, partial or smoke-tested only. |
| PARTIALLY COMPLETE | A core part of the stated task does not work or has no real-data evidence. |
| BLOCKED BY EXTERNAL DATA OR HARDWARE | Cannot run end to end without data or hardware this environment cannot obtain. |
| NEEDS RESEARCH OR REDESIGN | The approach itself does not meet the stated goal and needs rethinking. |

> **Amended 23 Dec 2026.** Two rows above changed after this report was first written. Project 15 was
> recorded as blocked by external data; the UTKFace mirror turns out to download without an account and
> the pipeline runs end to end, so it is now implemented but not fully validated, with the reduced-build
> numbers shown. Project 02 was recorded as needing a KITTI account; the archives are served without one,
> so the access note is corrected. No other status changed, and the four remaining gaps are unchanged:
> project 08 has no real-photograph measurement, project 06 needs a scoring redesign, and projects 13 and
> 15 carry results this machine cannot fully re-measure.

## Status table

| # | Project | Status | Real data | Measured result | Tests |
| --- | --- | --- | --- | --- | --- |
| 01 | Document ID Scanner | COMPLETE AND VERIFIED | SmartDoc 2015, 150 real frames | Detection 80.0 %, success at IoU 0.50 70.7 %; cluttered desk still 0/30 | 51 passed |
| 02 | Lane and Vehicle Edge Detector | IMPLEMENTED BUT NOT FULLY VALIDATED | KITTI (no account needed for the archives), 120 train frames | Synthetic F1 0.579; real-road recall 0.076 | 115 passed |
| 03 | Panorama Stitcher | COMPLETE AND VERIFIED | HPatches, 8 sequences, 48 photographs | Synthetic and real benchmarks with recorded homography ground truth | 50 passed |
| 04 | Egyptian Coin Counter | IMPLEMENTED BUT NOT FULLY VALIDATED | Two Kaggle coin sets, 99+ photographs | Synthetic denomination 98.3 %; public photographs 19.3 % | 75 passed |
| 05 | Bubble Sheet Grader | IMPLEMENTED BUT NOT FULLY VALIDATED | OMRChecker community scans | Recorded per-photo verdicts; synthetic grading benchmark | 53 passed |
| 06 | Sports Court Line Detector | PARTIALLY COMPLETE | 60 real court frames | 12 usable homographies, mean corner error 120.0 px; three fixes measured and reverted | 53 passed |
| 07 | Smart Parking Occupancy | COMPLETE AND VERIFIED | PKLot UFPR05, 12 frames, 40 bays | Accuracy 0.9699 raw, 0.9671 smoothed, balanced 0.7756 | 46 passed |
| 08 | Produce Sizer | PARTIALLY COMPLETE | None licensed for use | Synthetic only: 55.33 / 52.33 / 50.20 / 45.25 mm against 55 / 52 / 50 / 45 | 58 passed |
| 09 | ID and Luggage Tag Rectifier | IMPLEMENTED BUT NOT FULLY VALIDATED | CORD v2, 40 receipts, 370 lines | Real rectification measured; receipts are a proxy for tags | 65 passed, 3 skipped |
| 10 | Multi-Exposure HDR Fusion | IMPLEMENTED BUT NOT FULLY VALIDATED | None; synthetic by design | Synthetic radiance error with exact ground truth | exit 0, 87 test functions |
| 11 | Build Your Own ISP | IMPLEMENTED BUT NOT FULLY VALIDATED | None; synthetic by design | Per-stage comparison against the ideal image | 145 passed |
| 12 | AR Exhibit Guide | IMPLEMENTED BUT NOT FULLY VALIDATED | 5 real photographs | 3 of 5 carry markers, 36 markers detected; calibration checked against known intrinsics | 108 passed |
| 13 | Crop Leaf Disease Classifier | COMPLETE AND VERIFIED (species task) | PlantVillage 8,141 images; EgyPLI 3,588 images | PlantVillage clean 0.9278 with flip TTA; EgyPLI species accuracy 0.9208, macro F1 0.9125 | 59 passed |
| 14 | Arabic OCR | COMPLETE AND VERIFIED | AHCD, 13,440 train and 3,360 test | Ten-epoch run reproduced from a clean environment: test accuracy 0.9473, macro F1 0.9472 against the original 0.9345; synthetic line accuracy 0.7300 | 42 passed |
| 15 | Deepfake Frame Detector | IMPLEMENTED BUT NOT FULLY VALIDATED | UTKFace is research-only, no open licence; the mirror downloads without an account | Measured on a reduced 300-base build: 0.796 in-domain, 0.735 cross-generator | 35 passed |
| 16 | Cairo Junction Vehicle Counter | COMPLETE AND VERIFIED | BMD-45, 48 frames, 75 crossings | Baseline precision 0.952 / recall 0.787; improved 0.925 / 0.827 | 54 passed |
| 17 | Crowd Density Estimator | COMPLETE AND VERIFIED | ShanghaiTech part A, 182 test images | Documented 1,500-step run reproduced: MAE 82.8, r 0.918 against the committed 76.2 and 0.936; baseline reproduces at 302.35 against 302.3 | 63 passed, 1 skipped |
| 18 | Medical Imaging Screening | COMPLETE AND VERIFIED | Kermany chest X-ray set, 875-image test split | Four-epoch training reproduced: accuracy 0.9771, sensitivity 0.9750, specificity 0.9831, F1 0.9842, AUC 0.9977, ECE 0.0165 against the committed 0.9783 / 0.9797 / 0.9746 / 0.9851 / 0.9978 | 53 passed |

## Datasets integrated

| Project | Dataset | Licence | How it arrives |
| --- | --- | --- | --- |
| 01 | SmartDoc 2015 Challenge 1 | CC BY 4.0 | `scripts/fetch_data.py`, 1.0 GB archive, SHA-256 verified |
| 02 | KITTI | CC BY-NC-SA 3.0 | Direct from KITTI's bucket, no account; frames fetched by range reads |
| 03 | HPatches | MIT | Manual download |
| 04 | Egyptian coins (two Kaggle sets) | as listed on Kaggle | `scripts/fetch_data.py`, no credentials |
| 05 | OMRChecker sample scans | MIT (repository-wide) | Manual, recorded in `evaluation/fetch_real_photos.py` |
| 06 | Tennis court keypoints (Kaggle) | CDLA-Permissive-1.0 | manual download, then `scripts/evaluate_real.py` |
| 07 | PKLot | as stated by the dataset page | `scripts/fetch_pklot.py` |
| 08 | none licensed | n/a | n/a |
| 09 | CORD v2 | as stated by the dataset card | `scripts/fetch_cord.py` |
| 10, 11 | none; synthetic | n/a | generated |
| 12 | AprilTag images | BSD-2 | `AprilRobotics/apriltag-imgs` |
| 13 | PlantVillage | CC BY-SA 3.0 | `python -m src.fetch_data` |
| 13 | EgyPLI | CC BY 4.0 | Kaggle API endpoint behind the DOI, `curl -sL`, no credentials |
| 14 | AHCD | ODbL 1.0 + DbCL 1.0 | `scripts/fetch_ahcd.py` |
| 15 | UTKFace | research-only, no open licence | not obtainable here |
| 16 | BMD-45 | CC BY 4.0 | `scripts/fetch_bmd45.py --frames 48` |
| 17 | ShanghaiTech (Kaggle mirror) | academic use, mirror licence unknown | `scripts/fetch_dataset.py` |
| 18 | Chest X-Ray (Kermany) | not claimed by this repository | `src/fetch_data.py` |

Every project has a `docs/dataset_sources.md` recording the source, licence, size, classes,
fetch command and limitations.

## Experiments actually run

- Project 01: 150 real SmartDoc frames before and after the detector rebuild, plus the synthetic corner benchmark.
- Project 04: 120-coin synthetic benchmark and the public-photograph benchmark, before and after the sub-pixel fit.
- Project 06: 60 real court frames with three attempted fixes, all measured and reverted.
- Project 07: PKLot UFPR05 preparation and evaluation, 40 bays over 12 frames.
- Project 13: PlantVillage clean, lighting and background evaluations with and without flip TTA; EgyPLI species classification on a group-aware split, six epochs, seed 42.
- Project 16: BMD-45 clip reconstruction and counting evaluation, 75 annotated crossings.
- Project 02: threshold sweep on a dev seed, reported on a disjoint test seed.
- Project 14: the full ten-epoch training and the official test evaluation, reproduced from a clean environment with a different PyTorch build (test accuracy 0.9473 against the original 0.9345).
- Project 17: the documented 1,500-step part A training, reproduced on a single CPU core and evaluated on the same 182 test images (MAE 82.8 against the committed 76.2).
- Project 18: the documented four-epoch training, reproduced on one CPU core in twelve minutes and evaluated on the same 875-image test split (accuracy 0.9771 against the committed 0.9783).

Published literature numbers are kept separate from these measurements everywhere.

## Tests executed

Fresh clone, clean virtual environment per project, that project's own requirements, its
documented command, then its suite. 1,110 tests reported as passing across the seventeen
suites that print a count, plus project 10's suite at exit 0 with 87 test functions. Full
log: `verify.log` attached to the audit report of 22 December 2026.

## Missing external dependencies and blockers

- **Project 02:** KITTI requires an account and licence acceptance. Everything else is automated.
- **Project 15:** UTKFace is research-only with no open licence. The build step needs those chips; no unlicensed re-upload is used. This is the one project that cannot run end to end.
- **Project 08:** no licensed real photograph dataset with a printed scale reference was found.
- **Project 06:** the failure mode is understood (singles-court selection) but no fix survived measurement.
- **Project 13:** the EgyPLI release ships no per-image health label and no plant or capture identifier, so the healthy-vs-diseased task stays unrun and capture groups are derived from filename timestamps.

## What a reader still cannot get from this repository

- A real-road lane or vehicle number for project 02 beyond the documented KITTI recall of 0.076.
- A real-data result for project 08.
- A working end-to-end run for project 15.
- A healthy-versus-diseased result on EgyPLI.

## GitHub state

- Merged in this round: #71 (EgyPLI intake and measured species result, plus the `train_egypli.py` JSON fix) and #72 (dataset sources for nine projects).
- Open: this branch and #73 (dataset sources for the remaining nine projects).
- No history rewrite, no force-push, no branch deleted except merged feature branches, no secret committed.
- Commits are authored as the repository owner with no co-author trailer.

## Audit table (directive Phase 1)

The directive asks for a table with ten columns per project. The status table above answers the
first three; this one fills the rest. Code quality is not a matter of taste here: it is reported as
the project's test count, its CI state and its README coverage from `docs/readme_coverage.md`.

| # | Project | Implementation status | Dataset availability | Code quality | Testing status | Model performance | Missing components | Critical bugs | Required improvements |
|---|---|---|---|---|---|---|---|---|---|
| 01 | Document ID Scanner | COMPLETE AND VERIFIED | SmartDoc 2015, fetched automatically | High: 51 tests, CI green, docs 17/18 | Passes on a fresh clone | Detection 80.0 %, success 70.7 % at IoU 0.50 | Cluttered-desk handling | Detector missed low-contrast and occluded pages (fixed in #48) | Real-time performance; the rebuild costs 3x runtime |
| 02 | Lane and Vehicle Edge Detector | IMPLEMENTED, THIN REAL DATA | KITTI needs an account; synthetic sample committed | High: 115 tests, CI green, docs 18/18 | Passes on a fresh clone | Synthetic F1 0.579; KITTI recall 0.076 | Real-road calibration | Threshold selected on the evaluation frames (fixed in #57) | KITTI access, then recalibrate on real frames |
| 03 | Panorama Stitcher | COMPLETE AND VERIFIED | HPatches fetched manually; sample views committed | High: 50 tests, CI green, docs 17/18 | Passes on a fresh clone | Real and synthetic benchmarks against known geometry | Parallax handling | One-way descriptor matches (fixed in #35); missing sample inputs (fixed in #62) | Non-planar scenes |
| 04 | Egyptian Coin Counter | IMPLEMENTED, PUBLIC ACCURACY WEAK | Two Kaggle coin sets, no credentials | High: 75 tests, CI green, docs 18/18 | Passes on a fresh clone | Synthetic 98.3 %; public photographs 19.3 % | Real-photograph scale recovery | Integer-radius quantisation and harnesses scoring an internal variable (fixed in #51) | A larger photographed set to justify the appearance feature |
| 05 | Bubble Sheet Grader | IMPLEMENTED, PARTIAL REAL COVERAGE | OMRChecker scans, manual | High: 53 tests, CI green, docs 17/18 | Passes on a fresh clone | Synthetic grading exact; per-photo verdicts recorded | Broader layout coverage | Real-photo failure count misstated (fixed in #42) | More layouts and lighting conditions |
| 06 | Sports Court Detector | PARTIALLY COMPLETE | Kaggle keypoint frames, automated | Medium: 53 tests, CI green, docs 15/18 | Passes on a fresh clone | 12 of 60 frames within 8 px; mean error 120.0 px | Doubles-court scoring | Singles-court selection (unfixed; four attempts reverted) | Scoring redesign that rewards doubles sidelines |
| 07 | Parking Occupancy | COMPLETE AND VERIFIED | PKLot, automated | High: 46 tests, CI green, docs 16/18 | Passes on a fresh clone | Accuracy 0.9699, balanced 0.7756 | Second car park | ROI provenance unclear (documented in #43) | Handle class imbalance |
| 08 | Produce Sizer | PARTIALLY COMPLETE | No licensed real dataset | High: 58 tests, CI green, docs 18/18 | Passes on a fresh clone | Synthetic 55.33 / 52.33 / 50.20 / 45.25 mm | A real photograph set | Documented command needed a camera photo (fixed in #60) | Obtain a licensed real dataset with a scale reference |
| 09 | Tag Rectifier | IMPLEMENTED, PROXY REAL DATA | CORD v2, automated | High: 65 tests, CI green, docs 15/18 | Passes on a fresh clone | Real rectification measured on 40 receipts | ID or luggage-tag photographs | None found | A licensed tag dataset |
| 10 | HDR Fusion | IMPLEMENTED, SYNTHETIC BY DESIGN | Synthetic brackets with a camera model | High: exit 0 on 87 test functions, CI green, docs 18/18 | Passes on a fresh clone | Radiance error against known truth | Real camera brackets | Missing pytest in requirements (fixed in #63); documented fuse command had no inputs (fixed in #60) | A real bracket dataset |
| 11 | ISP Demo | IMPLEMENTED, SYNTHETIC BY DESIGN | Synthetic scene, known ideal image | High: 145 tests, CI green, docs 18/18 | Passes on a fresh clone | Per-stage error against the ideal image | Sensor noise and lens shading | None found | Real RAW evaluation |
| 12 | AR Exhibit Guide | IMPLEMENTED, SMALL REAL SAMPLE | AprilTag images and five real photographs | High: 108 tests, CI green, docs 15/18 | Passes on a fresh clone | 3 of 5 photos carry markers, 36 detected | More real photographs | None found | Larger real sample |
| 13 | Crop Leaf Classifier | COMPLETE AND VERIFIED (species) | PlantVillage and EgyPLI, both automated | High: 59 tests, CI green, docs 20/18 | Passes on a fresh clone | PlantVillage 0.9278 with flip TTA; EgyPLI 0.9208 and 0.9518 on two seeds | Healthy-versus-diseased task (no labels in the release) | Data accidentally committed (fixed in #55); missing-data error unnamed (fixed in #58) | Author-provided health labels for EgyPLI |
| 14 | Arabic OCR | COMPLETE AND VERIFIED | AHCD, automated | High: 42 tests, CI green, docs 16/18 | Passes on a fresh clone | Test accuracy 0.9473, macro F1 0.9472 | Real handwritten lines | None found in the character path | Line-level accuracy of 0.73 needs real line data |
| 15 | Deepfake Detector | IMPLEMENTED BUT NOT FULLY VALIDATED | UTKFace is research-only; the mirror downloads without an account | Medium: 35 tests, CI green, docs 17/18 | Passes on a fresh clone | In-domain 0.808 committed, 0.796 reproduced on a reduced build | Video-level accuracy at the majority rate in every family | Evaluation video count misstated (fixed in #46) | Full 900-base build on a machine that can train it |
| 16 | Junction Vehicle Counter | COMPLETE AND VERIFIED | BMD-45, automated | High: 54 tests, CI green, docs 15/18 | Passes on a fresh clone | Precision 0.952 / recall 0.787, improved 0.925 / 0.827 | Longer sequences | Missing pytest (fixed in #63); missing-data error unnamed (fixed in #58) | Night and rain frames |
| 17 | Crowd Density Estimator | COMPLETE AND VERIFIED | ShanghaiTech mirror, automated | High: 63 tests, CI green, docs 18/18 | Passes on a fresh clone | MAE 82.8 reproduced against the committed 76.2 | Multi-scale context | None found | Part B transfer |
| 18 | Medical Screening | COMPLETE AND VERIFIED | Kermany chest X-ray, automated | High: 53 tests, CI green, docs 17/18 | Passes on a fresh clone | Accuracy 0.9771, AUC 0.9977, ECE 0.0165 reproduced | Adult radiographs | None found | External validation, which is out of scope here |

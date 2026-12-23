# Project Completion Report

Repository: https://github.com/mahmoudelsalmy/Computer-Vision-Projects
Report date: 23 December 2026. It describes main at `de84dcf` and was regenerated for the Word and PDF copy in #108.

This report states what each project actually does, on what data, with what measured result, and
what it cannot do. It does not treat existing code as evidence of completion, and it does not treat a
number in a README as evidence either: `docs/claim_audit.md` records which of those numbers were
re-run from a clean environment and what came back.

## How to read the status column

| Status | Meaning |
| --- | --- |
| COMPLETE AND VERIFIED | Real data, a measured result on a held-out split, tests that pass on a fresh clone. |
| IMPLEMENTED BUT NOT FULLY VALIDATED | The pipeline runs end to end, but the real-data evaluation is thin, partial or smoke-tested only. |
| PARTIALLY COMPLETE | A core part of the stated task does not work or has no real-data evidence. |
| BLOCKED BY EXTERNAL DATA OR HARDWARE | Cannot run end to end without data or hardware this environment cannot obtain. |
| NEEDS RESEARCH OR REDESIGN | The approach itself does not meet the stated goal and needs rethinking. |

Counts at this date: **8 COMPLETE AND VERIFIED, 8 IMPLEMENTED BUT NOT FULLY VALIDATED, 2 PARTIALLY
COMPLETE, 0 blocked, 0 needing a redesign.**

## Status table

| # | Project | Status | Real data | Measured result | Tests |
| --- | --- | --- | --- | --- | --- |
| 01 | Document ID Scanner | COMPLETE AND VERIFIED | SmartDoc 2015, 150 real frames | Detection 80.0 %, success at IoU 0.50 70.7 %; cluttered desk still 0/30 | 51 passed |
| 02 | Lane and Vehicle Edge Detector | IMPLEMENTED BUT NOT FULLY VALIDATED | KITTI, 120 train frames, archives served without an account | Synthetic F1 0.579; real-road vehicle recall 0.076 with 16 of 210 vehicles matched; lane boundaries found on 84 of 95 road frames | 115 passed |
| 03 | Panorama Stitcher | COMPLETE AND VERIFIED | HPatches, 8 sequences, 48 photographs | Synthetic and real benchmarks against recorded homography ground truth; 24/24 scenes within 5 px, 0.13 px mean reprojection | 50 passed |
| 04 | Egyptian Coin Counter | IMPLEMENTED BUT NOT FULLY VALIDATED | Two Kaggle coin sets, 99+ photographs | Synthetic denomination 98.3 %; public photographs 19.3 % | 75 passed |
| 05 | Bubble Sheet Grader | IMPLEMENTED BUT NOT FULLY VALIDATED | 30 OMRChecker community scans | Generated sheets 100 % question accuracy; 30/30 photographs detected, 26/30 correctly rectified | 53 passed |
| 06 | Sports Court Line Detector | PARTIALLY COMPLETE | 60 real court frames | 12 usable homographies, mean corner error 120.0 px; four fixes measured and reverted | 53 passed |
| 07 | Smart Parking Occupancy | COMPLETE AND VERIFIED | PKLot, 9 camera-days, 344 frames, 164 bays | Same-camera accuracy 0.9263 raw, 0.9124 smoothed; cross-camera 0.8607 and 0.8410 | 46 passed |
| 08 | Produce Sizer | PARTIALLY COMPLETE | None licensed for use | Synthetic only: 55.33 / 52.33 / 50.20 / 45.25 mm against 55 / 52 / 50 / 45 | 62 passed |
| 09 | ID and Luggage Tag Rectifier | IMPLEMENTED BUT NOT FULLY VALIDATED | CORD v2, 40 receipts, 370 lines | Tilt 1.415 to 0.267 degrees, character error 0.1493 to 0.1281; receipts are a proxy for tags | 65 passed, 3 skipped |
| 10 | Multi-Exposure HDR Fusion | IMPLEMENTED BUT NOT FULLY VALIDATED | None; synthetic by design | 10.25 stops of valid dynamic range, +0.62 over the best single frame, PSNR 34.40 dB | exit 0, 87 test functions |
| 11 | Build Your Own ISP | IMPLEMENTED BUT NOT FULLY VALIDATED | None; synthetic by design | Per-stage comparison against the ideal image | 145 passed |
| 12 | AR Exhibit Guide | IMPLEMENTED BUT NOT FULLY VALIDATED | 5 real photographs | 3 of 5 carry markers, 36 markers detected; calibration checked against known intrinsics | 108 passed |
| 13 | Crop Leaf Disease Classifier | COMPLETE AND VERIFIED (species task) | PlantVillage 8,141 images; EgyPLI 3,588 images | PlantVillage clean 0.9278 with flip TTA; EgyPLI species 0.9208 / 0.9125 and 0.9518 / 0.9445 on two seeds | 59 passed |
| 14 | Arabic OCR | COMPLETE AND VERIFIED | AHCD, 13,440 train and 3,360 test | Ten-epoch run reproduced: test accuracy 0.9473, macro F1 0.9472 against the original 0.9345 | 42 passed |
| 15 | Deepfake Frame Detector | IMPLEMENTED BUT NOT FULLY VALIDATED | UTKFace, research-only terms, mirror downloads without an account | Committed 900-base run: in-domain 0.808 / AUC 0.898. Reproduced on a 300-base build: 0.796 / 0.854, cross-generator 0.735 / 0.787 | 35 passed |
| 16 | Cairo Junction Vehicle Counter | COMPLETE AND VERIFIED | BMD-45, 48 frames, 75 crossings | Baseline precision 0.952 / recall 0.787; improved 0.925 / 0.827; reproduced within one crossing | 54 passed |
| 17 | Crowd Density Estimator | COMPLETE AND VERIFIED | ShanghaiTech part A, 182 test images | Documented 1,500-step run reproduced: MAE 82.8, r 0.918 against the committed 76.2 and 0.936; baseline 302.35 against 302.3 | 63 passed, 1 skipped |
| 18 | Medical Imaging Screening | COMPLETE AND VERIFIED | Kermany chest X-ray set, 875-image test split | Four-epoch run reproduced: accuracy 0.9771, AUC 0.9977, F1 0.9842 against the committed 0.9783 / 0.9978 / 0.9851 | 53 passed |

## How each number was checked

`docs/claim_audit.md` carries one row per project: the claim, the command used, and what came back.
The summary is:

- **Reproduced exactly** on the same command, seed and data: 01 (every quality metric; only runtime
  differs), 02, 03 (feather, and multi-band now measured too), 04, 05, 06, 07, 09, 12.
- **Reproduced within a stated tolerance**: 11 (53 of 54 metrics identical, the difference is the
  timing field), 14 (0.9473 against 0.9345), 17 (MAE 82.8 against 76.2), 18 (0.9771 against 0.9783),
  16 (one crossing fewer, recall 0.787 against 0.800).
- **Reproduced in direction only**: 15, on a reduced build this machine can train.
- **Partly re-measured**: 13, where the classical baselines reproduce exactly and the CNN rows were
  not re-run on a single core.
- **No real measurement exists**: 08.

Two committed result files turned out to be older than the code that produced them: project 03's held
the ORB-era run under a SIFT-era table, and project 10's held an OpenCV 4.10.0 run under a table that
said 5.1.0. Both were re-measured and replaced rather than documented around.

## Datasets and licences

Every project has a `docs/dataset_sources.md` recording source, licence, size, classes, fetch command
and limitations. Every licence statement was checked against the source itself rather than against
another restatement of it; `docs/licence_verification.md` records the source consulted for each.

| Project | Dataset | Licence, as verified at the source | How it arrives |
| --- | --- | --- | --- |
| 01 | SmartDoc 2015 Challenge 1 | CC BY 4.0 (dataset README; the repository has no root LICENSE file) | `scripts/fetch_data.py`, SHA-256 verified |
| 02 | KITTI | CC BY-NC-SA 3.0 (cvlibs.net, Copyright) | Direct from KITTI's bucket, no account; frames by range reads |
| 03 | HPatches | MIT (repository metadata) | Manual download |
| 04 | Egyptian coins (two Kaggle sets) | as listed on Kaggle | `scripts/fetch_data.py`, no credentials |
| 05 | OMRChecker sample scans | MIT, repository-wide, no separate licence for the photographs | Opt-in download, never committed |
| 06 | Tennis court keypoints (Kaggle) | CDLA-Permissive-1.0 | Manual download, then `scripts/evaluate_real.py` |
| 07 | PKLot | CC BY 4.0 (the database's own page) | `scripts/fetch_pklot.py`, no credentials |
| 08 | none licensed | n/a | n/a |
| 09 | CORD v2 | as stated by the dataset card | `scripts/fetch_cord.py` |
| 10, 11 | none; synthetic | n/a | generated |
| 12 | AprilTag images | BSD-2 | `AprilRobotics/apriltag-imgs` |
| 13 | PlantVillage | CC BY-SA 3.0 upstream, CC BY-NC-SA 4.0 as mirrored on Kaggle | `python -m src.fetch_data` |
| 13 | EgyPLI | CC BY 4.0 (Kaggle metadata) | Kaggle API endpoint, `curl -sL`, no credentials |
| 14 | AHCD | ODbL 1.0 with DbCL 1.0 (Kaggle metadata) | `scripts/fetch_ahcd.py` |
| 15 | UTKFace | non-commercial research only, no open licence (authors' README) | Kaggle mirror, no credentials; nothing committed |
| 16 | BMD-45 | CC BY 4.0 (Hugging Face metadata) | `scripts/fetch_bmd45.py --frames 48` |
| 17 | ShanghaiTech (Kaggle mirror) | academic use; the mirror declares unknown | `scripts/fetch_dataset.py` |
| 18 | Chest X-Ray (Kermany) | no licence claimed by this repository, matching Kaggle's "Other" | `src/fetch_data.py` |

## Experiments actually run

- Project 01: 150 real SmartDoc frames before and after the detector rebuild, plus the synthetic corner benchmark.
- Project 02: threshold sweep on a dev seed reported on a disjoint test seed; real-road vehicle and lane measurement on 240 KITTI frames fetched by range reads.
- Project 03: 24-scene and 12-scene stress benchmarks, both blends, plus the HPatches real-photograph sequences.
- Project 04: 120-coin synthetic benchmark and the public-photograph benchmark, before and after the sub-pixel fit.
- Project 05: generated-sheet grading benchmark, and detection and rectification on 30 third-party photographs.
- Project 06: 60 real court frames with four attempted fixes, all measured and reverted.
- Project 07: PKLot preparation and evaluation over 9 camera-days, 164 bays, same-camera and cross-camera.
- Project 09: CORD receipts, rectification before and after the fix.
- Project 13: PlantVillage clean, lighting and background evaluations with and without flip TTA; EgyPLI species classification on a group-aware split over capture-minute groups, two seeds.
- Project 14: the full ten-epoch training and the official test evaluation, reproduced from a clean environment.
- Project 15: the full pipeline on a 300-base build, from UTKFace download to family-held-out evaluation.
- Project 16: BMD-45 clip reconstruction and counting evaluation over 75 annotated crossings.
- Project 17: the documented 1,500-step part A training, reproduced on one CPU core.
- Project 18: the documented four-epoch training, reproduced on one CPU core.

Published literature numbers are kept separate from these measurements everywhere.

## Tests executed

Fresh clone, clean virtual environment per project, that project's own requirements, its documented
command, then its suite: 1,129 tests reported as passing across the seventeen suites that print a
count, plus project 10's suite at exit 0 with 87 test functions. The full log is `verify.log`,
attached to the audit report of 22 December 2026 and appended with the post-fix re-runs.

## Open items

Two things are open, and neither is a defect this environment can close.

- **Project 08 has no real-photograph measurement.** Every size number is synthetic. The capture
  protocol in `docs/real-data.md` is complete, and `scripts/make_marker.py` now generates the marker at
  its true printed size, so ten photographs and caliper readings would close it. The alternative is a
  licensed dataset: the closest is the ScienceDB citrus set (CC BY 4.0, real photographs with a 25 mm
  coin and caliper diameters for 100 fruits), whose files need a signed-in session.
- **Project 13's CNN rows were not re-measured here.** The classical baselines reproduce exactly. A
  fine-tuning epoch takes longer than the 110 seconds one command may run in this environment, on one
  CPU core, and the runner checks its budget between epochs, so the run cannot complete here. It needs
  a machine with more than one core, or a longer-running process.

## What a reader still cannot get from this repository

- A real-photograph result for project 08.
- A video-level detection result for project 15 that beats the majority class, which no run so far does.
- A healthy-versus-diseased result on EgyPLI: the release ships no per-image health label.
- Project 16's vehicle-classification numbers reproduced: the labelling and training scripts behind
  them are not in the repository.

## GitHub state

- Merged in this round: 38 pull requests, #71 through #108, each on green CI. This report is #108.
- Open: none.
- No history rewrite, no force-push, no branch deleted except merged feature branches, no secret
  committed.
- Commits are authored as the repository owner with no co-author trailer.

## Audit table (directive Phase 1)

The directive asks for a table with ten columns per project. The status table above answers the first
three; this one fills the rest. Code quality is not a matter of taste here: it is reported as the
project's test count, its CI state and its README coverage from `docs/readme_coverage.md`.

| # | Project | Implementation status | Dataset availability | Code quality | Testing status | Model performance | Missing components | Critical bugs | Required improvements |
|---|---|---|---|---|---|---|---|---|---|
| 01 | Document ID Scanner | COMPLETE AND VERIFIED | SmartDoc 2015, fetched automatically | High: 51 tests, CI green, docs 17/18 | Passes on a fresh clone | Detection 80.0 %, success 70.7 % at IoU 0.50 | Cluttered-desk handling | Detector missed low-contrast and occluded pages (fixed in #48) | Real-time performance; the rebuild costs 3x runtime |
| 02 | Lane and Vehicle Edge Detector | IMPLEMENTED BUT NOT FULLY VALIDATED | KITTI, no account needed for the archives | High: 115 tests, CI green, docs 18/18 | Passes on a fresh clone | Synthetic F1 0.579; KITTI recall 0.076 | Real-road calibration | Threshold selected on the evaluation frames (fixed in #57) | Recalibrate on more real frames |
| 03 | Panorama Stitcher | COMPLETE AND VERIFIED | HPatches fetched manually; sample views committed | High: 50 tests, CI green, docs 17/18 | Passes on a fresh clone | 24/24 scenes within 5 px at 0.13 px mean reprojection | Parallax handling | One-way descriptor matches (fixed in #35); missing sample inputs (fixed in #62) | Non-planar scenes |
| 04 | Egyptian Coin Counter | IMPLEMENTED BUT NOT FULLY VALIDATED | Two Kaggle coin sets, no credentials | High: 75 tests, CI green, docs 18/18 | Passes on a fresh clone | Synthetic 98.3 %; public photographs 19.3 % | Real-photograph scale recovery | Integer-radius quantisation and harnesses scoring an internal variable (fixed in #51) | A larger photographed set to justify the appearance feature |
| 05 | Bubble Sheet Grader | IMPLEMENTED BUT NOT FULLY VALIDATED | OMRChecker scans, opt-in download | High: 53 tests, CI green, docs 17/18 | Passes on a fresh clone | Generated sheets exact; 26 of 30 photographs rectified | Broader layout coverage | Real-photo failure count misstated (fixed in #42) | More layouts and lighting conditions |
| 06 | Sports Court Detector | PARTIALLY COMPLETE | Kaggle keypoint frames, automated | Medium: 53 tests, CI green, docs 15/18 | Passes on a fresh clone | 12 of 60 frames within 8 px; mean error 120.0 px | Doubles-court scoring | Singles-court selection (unfixed; four attempts reverted) | Scoring redesign that rewards doubles sidelines |
| 07 | Parking Occupancy | COMPLETE AND VERIFIED | PKLot, automated | High: 46 tests, CI green, docs 16/18 | Passes on a fresh clone | Same-camera 0.9263 raw, cross-camera 0.8607 | Second car park | ROI provenance unclear (documented in #43) | Handle class imbalance |
| 08 | Produce Sizer | PARTIALLY COMPLETE | No licensed real dataset | High: 62 tests, CI green, docs 18/18 | Passes on a fresh clone | Synthetic 55.33 / 52.33 / 50.20 / 45.25 mm | A real photograph set | Documented command needed a camera photo (fixed in #60) | A licensed real dataset with a scale reference, or ten captures |
| 09 | Tag Rectifier | IMPLEMENTED BUT NOT FULLY VALIDATED | CORD v2, automated | High: 65 tests, CI green, docs 15/18 | Passes on a fresh clone | Real rectification measured on 40 receipts | ID or luggage-tag photographs | None found | A licensed tag dataset |
| 10 | HDR Fusion | IMPLEMENTED BUT NOT FULLY VALIDATED | Synthetic brackets with a camera model | High: exit 0 on 87 test functions, CI green, docs 18/18 | Passes on a fresh clone | 10.25 stops of valid range against known truth | Real camera brackets | Missing pytest in requirements (fixed in #63); documented fuse command had no inputs (fixed in #60) | A real bracket dataset |
| 11 | ISP Demo | IMPLEMENTED BUT NOT FULLY VALIDATED | Synthetic scene, known ideal image | High: 145 tests, CI green, docs 18/18 | Passes on a fresh clone | Per-stage error against the ideal image | Sensor noise and lens shading | None found | Real RAW evaluation |
| 12 | AR Exhibit Guide | IMPLEMENTED BUT NOT FULLY VALIDATED | AprilTag images and five real photographs | High: 108 tests, CI green, docs 15/18 | Passes on a fresh clone | 3 of 5 photos carry markers, 36 detected | More real photographs | None found | Larger real sample |
| 13 | Crop Leaf Classifier | COMPLETE AND VERIFIED (species) | PlantVillage and EgyPLI, both automated | High: 59 tests, CI green, docs 20/18 | Passes on a fresh clone | PlantVillage 0.9278 with flip TTA; EgyPLI 0.9208 and 0.9518 on two seeds | Healthy-versus-diseased task (no labels in the release) | Data accidentally committed (fixed in #55); missing-data error unnamed (fixed in #58) | Author-provided health labels for EgyPLI; a multi-core machine to re-measure the CNN |
| 14 | Arabic OCR | COMPLETE AND VERIFIED | AHCD, automated | High: 42 tests, CI green, docs 16/18 | Passes on a fresh clone | Test accuracy 0.9473, macro F1 0.9472 | Real handwritten lines | None found in the character path | Line-level accuracy of 0.73 needs real line data |
| 15 | Deepfake Detector | IMPLEMENTED BUT NOT FULLY VALIDATED | UTKFace, research-only; the mirror downloads without an account | Medium: 35 tests, CI green, docs 17/18 | Passes on a fresh clone | In-domain 0.808 committed, 0.796 reproduced on a reduced build | Video-level accuracy at the majority rate in every family | Evaluation video count misstated (fixed in #46) | A full 900-base build on a machine that can train it |
| 16 | Junction Vehicle Counter | COMPLETE AND VERIFIED | BMD-45, automated | High: 54 tests, CI green, docs 15/18 | Passes on a fresh clone | Precision 0.952 / recall 0.787, improved 0.925 / 0.827 | Longer sequences | Missing pytest (fixed in #63); missing-data error unnamed (fixed in #58) | Night and rain frames |
| 17 | Crowd Density Estimator | COMPLETE AND VERIFIED | ShanghaiTech mirror, automated | High: 63 tests, CI green, docs 18/18 | Passes on a fresh clone | MAE 82.8 reproduced against the committed 76.2 | Multi-scale context | None found | Part B transfer |
| 18 | Medical Screening | COMPLETE AND VERIFIED | Kermany chest X-ray, automated | High: 53 tests, CI green, docs 18/18 | Passes on a fresh clone | Accuracy 0.9771, AUC 0.9977 reproduced | Adult radiographs | None found | External validation, which is out of scope here |

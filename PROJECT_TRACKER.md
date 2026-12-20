# Project Tracker: Computer Vision Projects Portfolio

Repository: https://github.com/mahmoudelsalmy/Computer-Vision-Projects
Tracker date: 20 December 2026
State reflected: `main` at `0a949c1`, plus branch `feat/01-document-scanner-codex` at `454f9e8` and its pull request #1.

This tracker records the actual state of each project. A project is marked Completed only when its implementation is functional, its tests have actually passed, evaluation results exist, its documentation is complete, the technical review is approved, and the merge is approved. Nothing in this repository meets that bar today, so no row is Completed.

## Status values

Only these values are used in this tracker: Not Started, Research, In Development, Testing, Under Review, Revision Required, Completed.

Reading the columns:

- Implementation Status: whether the project's stated pipeline is implemented.
- Dataset Status: whether an appropriate dataset has been identified, its license verified, and its download and preparation documented.
- Testing Status: whether tests exist and whether they have been run.
- Evaluation Status: whether real metrics have been produced on real data.
- Documentation Status: whether the README and methodology describe what the code actually does, including results and limitations.
- ChatGPT Review Status: technical review state of the project's pull request.
- Pull Request: the open pull request, or `-` where no branch exists yet.

## Tracker

| Project ID | Project Name | Tier | Branch | Pull Request | Implementation Status | Dataset Status | Testing Status | Evaluation Status | Documentation Status | ChatGPT Review Status | Remaining Tasks | Blockers | Last Updated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01 | Automatic Document ID Scanner | 1 | `feat/01-document-scanner-codex` | #1 (draft, open) | Under Review | Research | Testing | Not Started | In Development | Under Review | Real document image set; detection success, corner accuracy and runtime metrics; committed output images; resolve open review findings | No dataset selected; candidate licences unverified | 2026-12-20 |
| 02 | Ring-Road Lane and Vehicle-Edge Detector | 1 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Tests for lane fit and ROI; day and night evaluation; temporal smoothing; lane-departure warning | No dashcam footage | 2026-12-20 |
| 03 | Landmark Campus Panorama Stitcher | 1 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Seam blending; support for more than two inputs; tests; sample photo series | No overlapping photo series | 2026-12-20 |
| 04 | Egyptian Currency Coin Counter and Sorter | 1 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Add `data/coin_sizes.json`; verified coin diameters and tolerances; automatic scale calibration; tests | Run fails on missing `data/coin_sizes.json` | 2026-12-20 |
| 05 | Automated Bubble Sheet Exam Grader | 1 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Perspective rectification; automatic grid detection; tests; 10 to 20 filled sample sheets | No template or filled sheets; grid is hand-measured | 2026-12-20 |
| 06 | Sports Court Line Detector and Top-Down Tactical View | 1 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Automatic corner detection; call the existing line overlay from the entry point; tests | Court corners supplied manually; no court images | 2026-12-20 |
| 07 | Smart Parking Occupancy Counter | 2 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Temporal smoothing; annotated output video; tests; per-bay ground truth | No parking-lot footage or bay ground truth | 2026-12-20 |
| 08 | Photogrammetric Fruit and Produce Sizer | 2 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Reference-object detection; camera calibration; tests; calibrated photographs | No calibrated images; scale is a manual argument | 2026-12-20 |
| 09 | Pilgrim ID and Luggage Tag Rectifier | 2 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Four-corner homography; optional OCR; documented privacy approach; tests | Privacy decision on tag imagery; no sample images | 2026-12-20 |
| 10 | Multi-Exposure HDR Fusion | 2 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Read exposure times from EXIF; exposure alignment; ghost removal; tests | No bracketed exposures; exposure times are hardcoded | 2026-12-20 |
| 11 | Build Your Own ISP Demo | 2 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Interactive UI; tests; Bayer sample data | No RAW or simulated Bayer samples | 2026-12-20 |
| 12 | AR Museum and Campus Exhibit Guide | 2 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | `solvePnP` pose estimation; anchored overlay; camera calibration; tests | No printed markers or calibration recording | 2026-12-20 |
| 13 | Egyptian Crop Leaf Disease Classifier | 3 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | kNN baseline for comparison; train, validation and test splits; accuracy, precision, recall and confusion matrix; tests | Dataset and license unverified | 2026-12-20 |
| 14 | Arabic OCR Character and Word Classifier | 3 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | CNN classifier, which does not exist yet; dataset and class mapping; recognition metrics; tests | Dataset access and class mapping unverified | 2026-12-20 |
| 15 | Deepfake Face-Swap Frame Detector | 3 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | CNN classifier, which does not exist yet; frame prediction; video-level aggregation; tests | FaceForensics++ access agreement required | 2026-12-20 |
| 16 | Cairo Junction Vehicle Counter and Classifier | 3 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Identity-based tracker to replace the per-frame centroid test; vehicle classification; tests; ground-truth hand count | No traffic footage or labelled vehicle crops | 2026-12-20 |
| 17 | Hajj and Umrah Crowd Density Estimator | 3 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Crowd-counting model; temporal trend; validation against annotated counts; tests | Public crowd dataset with research-only terms, unverified | 2026-12-20 |
| 18 | Medical Imaging Screening Classifier | 3 | - | - | In Development | Research | Not Started | Not Started | In Development | Not Started | Held-out evaluation; confusion matrix, precision, recall and calibration; patient-level split; imbalance handling; tests | Medical dataset license and ethics constraints unresolved | 2026-12-20 |

## Status counts

| Status | Implementation | Dataset | Testing | Evaluation | Documentation | Review |
|---|---|---|---|---|---|---|
| Completed | 0 | 0 | 0 | 0 | 0 | 0 |
| Under Review | 1 | 0 | 0 | 0 | 0 | 1 |
| Revision Required | 0 | 0 | 0 | 0 | 0 | 0 |
| Testing | 0 | 0 | 1 | 0 | 0 | 0 |
| In Development | 17 | 0 | 0 | 0 | 18 | 0 |
| Research | 0 | 18 | 0 | 0 | 0 | 0 |
| Not Started | 0 | 0 | 17 | 18 | 0 | 17 |

## Per-project detail behind the statuses

Project 01 is the only project whose implementation is reviewable. Its branch carries a 295-line implementation, input validation, write-failure handling and 25 synthetic tests that pass. What it lacks is everything that would make it a finished project: real document images, a measured detection rate, corner accuracy, runtime, committed output images, and a resolved technical review.

Projects 02, 03, 04, 05, 06, 08, 10, 11 and 12 implement part of their stated pipeline and are honest about the parts they do not implement. Projects 07, 09 and 16 implement the simpler half of their pipeline and leave the harder half, temporal reasoning or pose or tracking, absent. Projects 14, 15 and 17 do not implement their stated objective: 14 segments characters without a classifier, 15 extracts face crops without a detector, and 17 visualizes edge density with an explicit disclaimer that it is not a crowd count. Projects 13 and 18 train a model and print training loss, which is not an evaluation.

No project in this repository has produced a single accuracy, precision, recall, runtime or error-rate number on real data. Any statement about project quality in this portfolio is therefore still a statement about code, not about measured performance.

## Repository-level work that gates every row

The following items are not owned by any single project but block progress across the tracker:

1. 17 of 18 `requirements.txt` files cannot be parsed by pip. Project 01 is fixed on its branch.
2. The root `.gitignore` uses literal escape sequences and ignores nothing.
3. There is no CI workflow, so no row's Testing status can be kept honest automatically.
4. There is no `LICENSE` file.
5. Project 04 cannot run without `data/coin_sizes.json`.

These are tracked as Phase 0 of the roadmap in `AUDIT_REPORT.md`.

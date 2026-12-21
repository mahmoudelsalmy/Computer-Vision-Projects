# Project Tracker: Computer Vision Projects Portfolio

Repository: https://github.com/mahmoudelsalmy/Computer-Vision-Projects
Tracker date: 21 December 2026 (refreshed after PR #23)
State reflected: current open project PRs #1, #4–#6, #8–#12, #14–#22; repository hygiene PR #13 and requirements/CI PR #23 are merged.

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
| 02 | Ring-Road Lane-Markings Detector (vehicle detection not implemented) | 1 | `feat/02-lane-vehicle-edge-detector` | #4 (open) | In Development | Research | In Development | Not Started | In Development | Revision Required | Added slope filtering and synthetic regression tests for horizontal, vertical and noisy segments; run fresh CI; validate on day/night road footage | No real dashcam footage; no vehicle detector or temporal smoothing | 2026-12-21 |
| 03 | Landmark Campus Panorama Stitcher | 1 | `feat/03-panorama-stitcher` | #5 (open) | In Development | Research | In Development | Synthetic only | In Development | Revision Required | Canvas allocation limits and pathological-transform tests added; run fresh CI; test real overlapping photo series and improve low-overlap rejection | No real overlapping photo series; synthetic stress suite still records silent geometric failures | 2026-12-21 |
| 04 | Egyptian Currency Coin Counter and Sorter | 1 | `feat/04-coin-counter` | #6 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Add `data/coin_sizes.json`; verified coin diameters and tolerances; automatic scale calibration; tests | Run fails on missing `data/coin_sizes.json` | 2026-12-20 |
| 05 | Automated Bubble Sheet Exam Grader | 1 | `feat/05-bubble-sheet-grader` | #14 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Perspective rectification; automatic grid detection; tests; 10 to 20 filled sample sheets | No template or filled sheets; grid is hand-measured | 2026-12-20 |
| 06 | Sports Court Line Detector and Top-Down Tactical View | 1 | `feat/06-court-line-detector` | #12 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Automatic corner detection; call the existing line overlay from the entry point; tests | Court corners supplied manually; no court images | 2026-12-20 |
| 07 | Smart Parking Occupancy Counter | 2 | `feat/07-parking-occupancy` | #17 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Temporal smoothing; annotated output video; tests; per-bay ground truth | No parking-lot footage or bay ground truth | 2026-12-20 |
| 08 | Photogrammetric Fruit and Produce Sizer | 2 | `feat/08-produce-sizer` | #15 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Reference-object detection; camera calibration; tests; calibrated photographs | No calibrated images; scale is a manual argument | 2026-12-20 |
| 09 | Pilgrim ID and Luggage Tag Rectifier | 2 | `feat/09-tag-rectifier` | #8 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Four-corner homography; optional OCR; documented privacy approach; tests | Privacy decision on tag imagery; no sample images | 2026-12-20 |
| 10 | Multi-Exposure HDR Fusion | 2 | `feat/10-hdr-fusion` | #11 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Read exposure times from EXIF; exposure alignment; ghost removal; tests | No bracketed exposures; exposure times are hardcoded | 2026-12-20 |
| 11 | Build Your Own ISP Demo | 2 | `feat/11-isp-demo` | #9 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Interactive UI; tests; Bayer sample data | No RAW or simulated Bayer samples | 2026-12-20 |
| 12 | AR Museum and Campus Exhibit Guide | 2 | `feat/12-ar-exhibit-guide` | #10 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | `solvePnP` pose estimation; anchored overlay; camera calibration; tests | No printed markers or calibration recording | 2026-12-20 |
| 13 | Egyptian Crop Leaf Disease Classifier | 3 | `feat/13-crop-leaf-classifier` | #19 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | kNN baseline for comparison; train, validation and test splits; accuracy, precision, recall and confusion matrix; tests | Dataset and license unverified | 2026-12-20 |
| 14 | Arabic OCR Character and Word Classifier | 3 | `feat/14-arabic-ocr-classifier` | #18 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | CNN classifier, which does not exist yet; dataset and class mapping; recognition metrics; tests | Dataset access and class mapping unverified | 2026-12-20 |
| 15 | Deepfake Face-Swap Frame Detector | 3 | `feat/15-deepfake-detector` | #20 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | CNN classifier, which does not exist yet; frame prediction; video-level aggregation; tests | FaceForensics++ access agreement required | 2026-12-20 |
| 16 | Cairo Junction Vehicle Counter and Classifier | 3 | `feat/16-cairo-vehicle-counter` | #16 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Identity-based tracker to replace the per-frame centroid test; vehicle classification; tests; ground-truth hand count | No traffic footage or labelled vehicle crops | 2026-12-20 |
| 17 | Hajj and Umrah Crowd Density Estimator | 3 | `feat/17-crowd-density` | #22 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Crowd-counting model; temporal trend; validation against annotated counts; tests | Public crowd dataset with research-only terms, unverified | 2026-12-20 |
| 18 | Medical Imaging Screening Classifier | 3 | `feat/18-medical-screening` | #21 (open) | In Development | Research | Not Started | Not Started | In Development | Not Started | Held-out evaluation; confusion matrix, precision, recall and calibration; patient-level split; imbalance handling; tests | Medical dataset license and ethics constraints unresolved | 2026-12-20 |

## Status counts (historical baseline; recalculate after each PR update)

| Status | Implementation | Dataset | Testing | Evaluation | Documentation | Review |
|---|---|---|---|---|---|---|
| Completed | 0 | 0 | 0 | 0 | 0 | 0 |
| Under Review | 1 | 0 | 0 | 0 | 0 | 1 |
| Revision Required | 0 | 0 | 0 | 0 | 0 | 0 |
| Testing | 0 | 0 | 1 | 0 | 0 | 0 |
| In Development | 17 | 0 | 0 | 0 | 18 | 0 |
| Research | 0 | 18 | 0 | 0 | 0 | 0 |
| Not Started | 0 | 0 | 17 | 18 | 0 | 17 |

## Per-project detail behind the statuses (audit snapshot from 20 December 2026; newer PR evidence is summarized in the current PR discussions)

Project 01 is the only project whose implementation is reviewable. Its branch carries a 295-line implementation, input validation, write-failure handling and 25 synthetic tests that pass. What it lacks is everything that would make it a finished project: real document images, a measured detection rate, corner accuracy, runtime, committed output images, and a resolved technical review.

Projects 02, 03, 04, 05, 06, 08, 10, 11 and 12 implement part of their stated pipeline and are honest about the parts they do not implement. Projects 07, 09 and 16 implement the simpler half of their pipeline and leave the harder half, temporal reasoning or pose or tracking, absent. Projects 14, 15 and 17 do not implement their stated objective: 14 segments characters without a classifier, 15 extracts face crops without a detector, and 17 visualizes edge density with an explicit disclaimer that it is not a crowd count. Projects 13 and 18 train a model and print training loss, which is not an evaluation.

No project in this repository has produced a single accuracy, precision, recall, runtime or error-rate number on real data. Any statement about project quality in this portfolio is therefore still a statement about code, not about measured performance.

## Repository-level work that gates every row

The following items are not owned by any single project but block progress across the tracker:

1. The merged root `.gitignore` and `LICENSE` now exist; the MIT license applies to repository-authored code only, not third-party datasets or assets.
2. A Python 3.11 workflow is active. After PR #23 it compiles all Python sources, validates all 18 dependency files, installs dependencies and runs the Project 01 tests. Run `50686575183` passed. This is not runtime validation of Projects 02–18.
3. PR #23 repaired all 18 `requirements.txt` files on `main` and added automated format validation. Feature branches still require reconciliation with current `main` before merge; a passing requirements-format check does not prove every project's dependencies or runtime are correct.
4. Project 04 still requires verified coin-diameter calibration/configuration before its default command and denomination results can be trusted.

These are tracked as Phase 0 of the roadmap in `AUDIT_REPORT.md`.


## Update after repository CI repair and current project revisions (21 December 2026)

- PR #23 merged requirements-file repairs for all 18 projects and extended CI. The passing run is [50686575183](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50686575183).
- The CI run compiled Python sources, validated dependency-file formatting, installed the Project 01 dependencies and passed its tests. It did not execute the other 17 project pipelines.
- Project 02 PR #4 now explicitly scopes the implementation to lane-marking detection. It rejects near-horizontal and near-vertical Hough segments and adds synthetic regression cases. No real-road evaluation has been performed.
- Project 03 PR #5 now bounds panorama canvas allocation (100 million pixels and 30,000 pixels per side) and adds tests for extreme translations, invalid transforms and non-positive dimensions. Its benchmark remains synthetic; the documented low-overlap stress suite includes silent geometric failures.
- The PR branches are not automatically considered integrated with the latest main merely because repository-level PR #23 passed. Each branch still needs its own CI result and review before merge.


## CI evidence update (21 December 2026, latest verified runs)

Project-specific GitHub Actions workflows have now been added to the feature branches for Projects 05–12 and 15–17. The following runs completed successfully, including dependency installation, source compilation, and the existing pytest suite:

| Project | PR | Workflow run | Result |
|---|---:|---|---|
| 05 — Bubble Sheet Grader | #14 | [50688477220](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50688477220) | Passed (51 tests) |
| 06 — Court Line Detector | #12 | [50688528009](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50688528009) | Passed |
| 07 — Parking Occupancy | #17 | [50689383650](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689383650) | Passed |
| 08 — Produce Sizer | #15 | [50689401479](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689401479) | Passed |
| 09 — Tag Rectifier | #8 | [50689541545](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689541545) | Passed |
| 10 — HDR Fusion | #11 | [50689659877](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689659877) | Passed after adding pytest to the workflow install step |
| 11 — ISP Demo | #9 | [50689547710](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689547710) | Passed |
| 12 — AR Exhibit Guide | #10 | [50689551486](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689551486) | Passed |
| 15 — Face-Swap Frame Detector | #20 | [50689606701](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689606701) | Passed |
| 16 — Cairo Vehicle Counter | #16 | [50689664796](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689664796) | Passed after adding pytest to the workflow install step |
| 17 — Crowd Density Estimator | #22 | [50689614502](https://github.com/mahmoudelsalmy/Computer-Vision-Projects/actions/runs/50689614502) | Passed |

Projects 13, 14 and 18 have focused archive-extraction security workflows that passed earlier (runs 50688151237, 50688262983 and 50688238300 respectively). These are narrow security/compilation checks, not full ML model evaluation. Project 01 has 25 synthetic tests reported in its PR discussion; Project 02–04 have prior branch CI evidence (runs 50688027212, 50688032192 and 50688036133 respectively). The repository-wide main-branch workflow also continues to validate source compilation and all 18 requirements files, and tests Project 01 only.

**Interpretation:** a passing workflow means the code compiled and the tests present in that branch passed. It does not establish real-scene accuracy, dataset licensing, calibration quality, generalization, or completion of the stated project objective. In particular, Projects 08–12 and 15–17 still have the real-data and scope limitations recorded in their PR discussions above.

**Branch integration blocker:** a fresh comparison against `main` found every open project branch diverged from `main` (8 commits behind, with 2–8 commits ahead depending on project). The GitHub contents/ref operations available here do not provide a safe automatic rebase for these diverged histories. No force update or speculative merge was performed. Each branch must be reconciled and its PR rechecked before merge.

**PR mapping clarification:** PR #15 is Project 08 (Produce Sizer); Project 15 is PR #20. A correction was posted to PR #15 and the Project 15 CI result was recorded on PR #20.

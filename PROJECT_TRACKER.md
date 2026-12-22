# Project Tracker: Computer Vision Projects Portfolio

Repository: https://github.com/mahmoudelsalmy/Computer-Vision-Projects
Tracker date: 22 December 2026.
State reflected: `main` after all 18 project branches were merged on 21 December 2026 and follow-ups #33–#49
were merged on 22 December 2026. The table records original project merge commits and subsequent follow-ups
where relevant.

This tracker records what is actually in the repository, not what is planned. A row is `Merged` only when the project is implemented, its test suite runs, its results are measured on stated data, its README states its limitations, and its work is on `main`.

## Status values

- **Merge status**: `Merged` (on `main`) or `Not merged` (with the reason).
- **Benchmark status**: `Measured` (numbers produced by a committed script on data whose ground truth is stated), `Synthetic only` (measured, but no real data), `Not measured` (no numbers).
- **Dataset and licence status**: `Verified` (licence read at the source and stated in the project README), `Research-only` (source restricts use to research and the project says so), `No external data` (nothing downloaded).

Test counts are from `python -m pytest -q tests` in each project directory at this commit, with that project's `requirements.txt` installed.

## Tracker

| # | Project | Branch | PR | PR state | Merge commit | Tests | Benchmark status (what backs it) | Dataset and licence | Limitation that matters | Merge status |
|---|---|---|---|---|---|---|---|---|---|---|
| 01 | Automatic Document and ID Scanner | `feat/real-data-evaluations`; detector follow-up #48 | #26; follow-up #48 | merged 2026-12-21; detector follow-up merged 2026-12-22 | `7da9961cd12007a1a03e66abd4f3b07bbf1114ce` | 50 | Measured, synthetic and real: 120 rendered cases with known corners, median corner error 0.24 px and mean 2.66 px; 150 real SmartDoc 2015 frames, detection 80.0 %, success at IoU 0.50 in 70.7 %, median corner error 2.34 px and median IoU 0.9865 on the frames it detects | SmartDoc 2015 Challenge 1, CC BY 4.0, licence read at the source and stated in the README; subset downloaded by script, not committed | Detection on real frames is 80.0 %, but 0 of 30 frames succeed on a cluttered desk where a marker and a cable cross the sheet, and the plain light table succeeds in 20 of 30 where the page shadow can be taken for the page edge; OCR and identity checks are out of scope | Merged |
| 02 | Ring-Road Lane and Vehicle-Edge Detector | `feat/02-lane-vehicle-edge-detector` | #4; follow-ups #39, #40 | merged 2026-12-21; yaw-protocol and HOG documentation follow-ups merged 2026-12-22 | `b03822585228d6c26c35fa0097e8cd04a88e5c58` | 110 | Measured, synthetic and real: synthetic lanes 99% within 0.25 m and 2 degrees; KITTI lanes median 32 px, vehicles precision 0.37 recall 0.076 against 0.35 / 0.238 for a HOG+SVM baseline | KITTI, CC BY-NC-SA 3.0, non-commercial evaluation, not committed | Real-footage vehicle recall is far too low to use; lanes are not lane-accurate; HOG uses fixed SVM C=0.01 and only the decision threshold is selected on dev frames | Merged |
| 03 | Landmark and Campus Panorama Stitcher | `feat/03-panorama-stitcher` | #5; SIFT follow-up #35 | merged 2026-12-21; SIFT follow-up merged 2026-12-22 | original `0c7481509f49b3df5dc57403979324aa726d41da`; follow-up `bfa9ee5dce9709a6cddf89c4e93d284a6c85b7e4` | 50 | Measured, synthetic and real baseline: SIFT standard 24/24 within 5 px (mean 0.128 px, max 2.826 px); low-overlap stress 12/12 stitched, 11/12 within 5 px (mean 1.180 px, max 25.786 px); HPatches 5/8 sequences stitched with the prior ORB matcher, not re-evaluated with SIFT | HPatches, MIT licence per the dataset; not committed, and only the derived panoramas are shipped | One of twelve low-overlap synthetic cases remains above 5 px; HPatches SIFT transfer still needs evaluation | Merged |
| 04 | Egyptian Currency Coin Counter and Sorter | `feat/04-coin-counter` | #6; follow-up #33 | merged 2026-12-21; diagnostic follow-up merged 2026-12-22 | `6b9c8cae8f4d55399d04be071cb6b24e22d18ce6` | 67 | Measured, real and synthetic: 13 held-out public photos, denomination accuracy 1.2% with box scale and 20.5% with fitted scale (44.6% unassigned in the latter); synthetic fronto-parallel scenes 87.5% denomination accuracy; PR #33 adds a 25-case synthetic oblique-geometry diagnostic comparing Hough and ellipse-major measurements | Kaggle `osamaomargaweesh/egyptian-coins` (CC BY 4.0) and `amrable/egyptian-coins` (no stated licence, unlabelled); not committed | Real-photo denomination accuracy remains poor; the oblique benchmark is controlled synthetic geometry, not evidence of real-photo accuracy | Merged |
| 05 | Automated Bubble-Sheet Exam Grader | `feat/05-bubble-sheet-grader` | #14 | merged 2026-12-21 | `1d8f2c041238907ddafd25094ccd2a9786476813` | 53 | Measured: 12 clean and 24 captured generated sheets, 100% question accuracy over 1,440 questions, mean score error 0; 30 third-party photographs detected, 26 correctly rectified | Template rendered by this repository; OMRChecker community scans (MIT repository licence) are opt-in and none is committed | Thresholds were calibrated on generated marks and are not validated for handwriting | Merged |
| 06 | Sports Court Line Detector and Top-Down View | `feat/06-court-line-detector` | #12 | merged 2026-12-21 | `8d99eaf02c61ac685122b1ed3622d5e308ff50c2` | 53 | Measured, synthetic and real: 100 synthetic frames, court found 100/100, 89 within 8 px; 60 real photographs, 44 found, 12 within 8 px, median corner error 68.3 px | Kaggle Tennis Court Keypoints, CDLA-Permissive-1.0 as claimed by that listing, not committed | Line grouping is not reliable on cluttered backgrounds | Merged |
| 07 | Smart Parking Occupancy Counter | `feat/07-parking-occupancy` | #17 | merged 2026-12-21 | `3acf17126cf0aa72472666dff670efd1bd177c1a` | 46 | Measured, real: PKLot held-out days 0.9263 raw and 0.9124 smoothed accuracy (200 bay-frames); cross camera 0.8607 / 0.8410; per-camera calibration 0.9481 and 0.9699 | PKLot, CC BY 4.0, not committed | Domain shift between cameras, long shadows, box ROIs rather than painted bays | Merged |
| 08 | Photogrammetric Fruit and Produce Sizer | `feat/real-data-evaluations` | #26 | merged 2026-12-21 | `7da9961cd12007a1a03e66abd4f3b07bbf1114ce` | 56 | Measured, synthetic only: 120 rendered scenes, 298 matched items, size MAE 1.84 mm and MAPE 3.41%; no real-photograph number, because no licensed dataset with per-item physical size exists for this metric | No external data; six licensed candidates were searched for, examined and rejected with the reason and the licence as stated at each source in `docs/real-data.md` | Partial occlusion dominates the error (6.43 mm MAE occluded against 0.67 mm unoccluded), and there are still no real photographs: a ten-minute capture protocol and a scoring script are in place, and the results files appear only when captures exist | Merged |
| 09 | Pilgrim ID and Luggage Tag Rectifier | `feat/09-tag-rectifier` | #8 | merged 2026-12-21 | `f682256e89348521f8e86a751537c78544d64766` | 65 (3 skipped) | Measured, synthetic and real: 120 rendered scenes, 95.8% rectified within 5 px of the true corners; 370 annotated lines from 40 CORD v2 receipts | CORD v2, CC BY 4.0, not committed | No tag imagery is committed or needed; OCR is out of scope, so identity data is not handled at all | Merged |
| 10 | Multi-Exposure HDR Fusion | `feat/10-hdr-fusion` | #11 | merged 2026-12-21 | `3f62f75e207de9e7e95bf49fa979f528383a7c68` | 118 | Measured, synthetic and real: 30 synthetic scenes against known radiance; 4 Cambridge deghosting scenes with real EXIF exposure times | Cambridge multi-exposure stacks, CC BY 4.0, not committed | Handheld stacks ghost where motion is not corrected; the synthetic scenes have no real camera | Merged |
| 11 | Build Your Own ISP Demo | `feat/11-isp-demo` | #9; follow-up #45 | merged 2026-12-21; held-out colour metrics and stage timings corrected in #45 (merged 2026-12-22) | `282d33eab2f354dd8d4f25c90c4487bed32a53e1` | 145 | Measured: stage-by-stage PSNR, SSIM, Delta-E 76 and MAE against a LibRaw render, plus synthetic Bayer ground truth | CC0 raw sample downloaded from raw.pixls.us, not committed; derived figures only | One raw sample and synthetic data; no sensor-level validation | Merged |
| 12 | AR Museum and Campus Exhibit Guide | `feat/12-ar-exhibit-guide` | #10 | merged 2026-12-21 | `18085ed0a4d3d276b66fb337abc3748432ff6228` | 108 | Measured, synthetic and real: rotation error 0.199 degrees and reprojection error 0.032 px with calibration, 122.81 degrees uncalibrated; RMS 0.046 px on real marker images | Generated markers; AprilTag assets (BSD-2) are not committed | Calibration is validated on synthetic poses and marker images, not on an exhibit floor | Merged |
| 13 | Egyptian Crop Leaf Disease Classifier | `feat/13-crop-leaf-classifier` | #19 | merged 2026-12-21 | `f6c6e6d6dbfead34b81961f36f74f9dcb4e733db` | 43 | Measured, real: CNN 0.9232 accuracy clean, 0.8968 under lighting stress, 0.7665 under background stress | PlantVillage, CC BY-SA 3.0 as declared by the authors, not committed | Accuracy collapses when the background changes, so it is not field-ready | Merged |
| 14 | Arabic OCR Character and Word Classifier | `feat/14-arabic-ocr-classifier` | #18 | merged 2026-12-21 | `a9fc6075bc681b57e45bb3a5b7bc77827e02bb19` | 42 | Measured, real: 0.9345 character accuracy and macro F1 0.9343; 0.7100 end-to-end accuracy including segmentation | AHCD, ODbL 1.0 for the database and DbCL 1.0 for the contents, not committed | End-to-end word accuracy is 0.71, well below the per-character number | Merged |
| 15 | Deepfake Face-Swap Frame Detector | `feat/15-deepfake-detector` | #20; follow-up #46 | merged 2026-12-21; evaluation video count corrected in #46 (merged 2026-12-22) | `410a6548208eb96f8081a8e1050d27060951d8fc` | 35 | Measured, real faces with generated manipulations: in-domain accuracy 0.808 and AUC 0.898; cross-generator AUC 0.756; cross-tampering AUC 0.518; unmanipulated control 0.497 | UTKFace, no open licence (research use per its own repository), not committed | Detection does not transfer to other manipulation types: cross-tampering is chance level | Merged |
| 16 | Cairo Junction Vehicle Counter and Classifier | `feat/16-vehicle-counter` | #16 | merged 2026-12-21 | `89ebb6358639a96770bd1f1ce54c46938fe356ee` | 52 | Measured on reconstructed clips: F1 0.881 over 75 crossings, 0.941 precision on tuning clips and 0.912 on held-out clips | BMD-45, CC BY 4.0, not committed; clips are rebuilt from real crops and a real road with synthetic motion | Motion is synthetic, so occlusion and traffic dynamics are not tested | Merged |
| 17 | Hajj and Umrah Crowd Density Estimator | `feat/17-crowd-density` | #22 | merged 2026-12-21 | `a7f2e948854ef06e93261b6178cc161bd961b667` | 63 (1 skipped) | Measured, real: ShanghaiTech part A MAE 76.2 against 128.1 for a from-scratch model and 303.7 for a constant; part B MAE 32.1 | ShanghaiTech, research-only terms, Kaggle mirror declares "Unknown"; not committed | Single view and single frame: no tracking, no flows; the data is research-only | Merged |
| 18 | Medical Imaging Screening Classifier | `feat/18-medical-screening` | #21 | merged 2026-12-21 | `24283ab2730b82535d1e52addbd67235d9574af5` | 53 | Measured, real: patient-grouped split, ROC AUC 0.9978, accuracy 0.9783, sensitivity 0.9797, specificity 0.9746, ECE 0.0242 | Chest X-Ray Images (Pneumonia), Mendeley doi:10.17632/rscbjbr9sj, research use only (the page offers no Creative Commons licence), not committed | Not a diagnostic device and not validated outside this dataset; the high scores are consistent with known dataset shortcuts | Merged |

## Status counts

| Measure | Count |
|---|---|
| Projects on `main` | 18 of 18 |
| Original project pull requests merged | 18 |
| Follow-up pull requests merged | 16 (#33–#49) |
| Suites with a measured benchmark | 18 |
| Suites with real (non-synthetic) data behind the headline number | 12 (02, 04, 05, 06, 07, 09, 10, 12, 13, 14, 17, 18); 16 is measured on clips rebuilt from real crops with synthetic motion |
| Datasets committed to the repository | 0 |
| Projects validated on data from outside their own benchmark | 0 |

## Follow-up corrections merged on 22 December 2026

- **#38–#44:** tracker count, Project 02/05/07/10 documentation and protocol corrections were merged; no benchmark scores were changed by the documentation-only corrections.
- **#45 (Project 11):** README held-out bottom-half colour baseline corrected to MAE 10.13 and Delta-E 76 10.52; stage timings aligned with the committed benchmark (full pipeline 3.00 ms).
- **#46 (Project 15):** README evaluation total corrected to 144 videos (three test families × 48); per-family scored counts and model metrics were unchanged.
- **#48 (Project 01):** the detector was replaced with a multi-map one. Seven contour sources (luminance and CLAHE Canny maps, a per-channel colour edge map, and Otsu region masks on blurred luminance and saturation), candidates filtered by corner-angle plausibility, ranked by edge support weighted by size instead of by area alone, and the winner refined by fitting a line to the edge pixels along each side. On the same 150 SmartDoc frames detection rose from 34.7 % to 80.0 % and success at IoU 0.50 from 34.0 % to 70.7 %, with the plain light table going from 0 of 30 detections to 26 of 30; the synthetic suite stayed at 120 of 120 with median corner error 2.33 px to 0.24 px. Runtime rose from 31.9 ms to 92.4 ms on the synthetic canvas. The cluttered desk remains at 0 of 30 successes and is documented as a limitation.
- **#49 (repository):** static analysis of all 330 Python files (pyflakes F821, F811, F841) found a shadowed duplicate `stage_stress` definition in Project 13, a missing `Optional` import in Project 15 `gradcam.py`, and three unused locals in Projects 02, 08 and 11. All were removed or corrected with no behaviour change; the affected suites are unchanged.

## What is not done, and why

- **External validation remains outstanding.** The projects have measured results on named public or synthetic datasets, but none has been independently validated on data collected for this repository by another operator, camera, scanner or site. This is distinct from the real-dataset evaluations documented in individual projects.
- **Project 01 has a real-data result that is now usable, but it is not field-ready.** PR #26 added 150 SmartDoc 2015 frames; follow-up #48 raised detection from 34.7% to 80.0% (120/150) and success at IoU 0.50 from 34.0% to 70.7%, with median corner error 2.34 px on the frames it detects. The cluttered-desk background still fails in 30 of 30 frames, and on the plain light table the detector can follow the page shadow instead of the paper edge (worst successful frame 55 px). Runtime roughly doubled.
- **Project 08 has no suitable licensed real-photo size dataset.** PR #26 documents six rejected candidates and adds a capture/evaluation protocol. The real-capture result files are intentionally absent until measured caliper-labelled captures are collected; no real-photo accuracy is claimed.
- **Project 03 is substantially improved but not fully solved.** PR #35 replaces ORB with reciprocal SIFT matching and adds pairwise photometric/geometry diagnostics. The standard synthetic suite is 24/24 within 5 px; the 12-scene low-overlap suite improves from 5/12 to 11/12 within 5 px, with mean error 1.18 px. One four-view case remains at 7.03 px mean and 25.79 px maximum. HPatches has not yet been re-evaluated with SIFT. Producing a panorama is not proof of correct geometry.
- **The supported dependency environment is now explicit.** PR #27 pins all eighteen projects to `opencv-contrib-python>=5.1,<5.2` and `numpy>=2.0`, fixes Project 12's float-point input defect, and records clean-environment test results for all eighteen suites. Project 05's committed template is renderer-specific, which is why the OpenCV range remains bounded.
- **No clinical, safety or operational readiness is claimed.** Project 18 is not a diagnostic device; projects 02, 06, 07, 13, 15, 16 and 17 retain the dataset-shift, recall, baseline or transfer limitations stated in their project READMEs.

## Per-project detail behind the statuses

**01** has both a synthetic benchmark and a 150-frame SmartDoc real-data evaluation. Follow-up #48 rebuilt the detector around seven edge and region maps, edge-support ranking and per-side line refinement: detection is 80.0% and success at IoU 0.50 is 70.7%, with median corner error 2.34 px. The cluttered-desk background still fails completely, and the runtime roughly doubled, so the README states both next to the gain.

**02** reports its two halves separately because they fail differently: the lane stage fits both boundaries in 100% of synthetic frames and 92% of KITTI frames, while the vehicle stage finds fewer than one real vehicle in ten. The HOG + linear SVM baseline in the same project shows that the task, not only the geometry, is hard at this size.

**03** now uses SIFT reciprocal matching. Its standard synthetic benchmark is 24/24 within 5 px, and low-overlap stress is 11/12 within 5 px (mean 1.18 px); one four-view case remains above tolerance. The HPatches table still reflects the earlier ORB matcher and has not yet been re-evaluated with SIFT.

**04** is the clearest case of a measured result that is not good: detection works on public photos, denomination assignment from coin diameter reaches 1.2% accuracy there, and both numbers are in the README.

**05** separates generated-sheet accuracy (100% on 1,440 questions) from third-party photograph detection (26 of 30 rectified correctly), and states that the thresholds are not validated for handwriting.

**06** is the widest gap between synthetic and real in the repository: 89 of 100 synthetic frames within 8 px, 12 of 44 real detections within 8 px.

**07** was re-measured after its bay polygons were rebuilt from camera-days outside the evaluation; the numbers did not move, and the README says so rather than presenting the re-run as an improvement.

**09** keeps identity data out of the repository entirely: no tag imagery is committed, and OCR is out of scope.

**10** measures against a known radiance map, so its error figures are against ground truth rather than against another implementation.

**11** reports every ISP stage separately against a LibRaw render, so a wrong stage can be found rather than inferred from the final image. Follow-up #45 aligns the held-out colour baseline and per-stage timing table with the committed result files.

**12** reports the uncalibrated control next to the calibrated result so the value of calibration is visible.

**13** reports the background-stress number as the headline limitation: 0.9232 clean against 0.7665 with a different background.

**14** reports word-level accuracy (0.7100) next to character accuracy (0.9345) because the first is what a user would experience.

**15** reports the unmanipulated control (0.497) so the in-domain result cannot be read as a general deepfake detector. Follow-up #46 corrects the evaluation video total to 144 across the three test families.

**16** labels its clips as reconstructions: real vehicle crops and a real road surface, synthetic motion. The example frame is pixelated so no pedestrian or number plate is identifiable.

**17** reports a constant-prediction baseline (MAE 303.7) next to the model so the gain is visible.

**18** rebuilds the split by patient group before measuring, states that the resulting scores are consistent with dataset shortcuts, and carries the non-diagnostic warning at the top of its README. Its licence statement was corrected to the research-only term the Mendeley page actually states.

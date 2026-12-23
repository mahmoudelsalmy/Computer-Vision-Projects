# Claim audit

Every project makes numeric claims in its README. This file records which of those claims were
re-run and what came back, so a reader can tell a verified number from a quoted one.

Method: run the command the README names, in a clean virtual environment, and compare the output
with the committed record. Where a claim could not be re-run, it says why.

| Project | Claim | How it was checked | Result |
| --- | --- | --- | --- |
| 02 | Real-road vehicle recall 0.076, 16 of 210 ground-truth vehicles matched, on 70 KITTI frames; lane boundaries on KITTI road frames | `TIER_1_FOUNDATIONAL/02_Ring_Road_Lane_Vehicle_Edge_Detector/scripts/evaluate_kitti_road.py --part vehicles` on the 240 frames the committed frame lists name, fetched by range reads from the KITTI archives | Vehicles reproduced exactly: 70 frames, 210 ground truth, 43 predictions, 16 true positives, 27 false positives, precision 0.372, recall 0.0762, mean matched IoU 0.7252. Lanes re-ran on all 95 road frames carrying an ego-lane mask, where the committed report used 24: 84/95 both boundaries found (0.884), mean error 62.9 px against 67.0 px, rows within 10 px 0.343 against 0.313 |
| 03 | 24 synthetic scenes: 24/24 stitched, 24/24 within 5 px, mean reprojection 0.13 px, overlap PSNR 31.88 dB, SSIM 0.969; stress suite 12 scenes: 11/12 within 5 px, mean 1.18 px | `TIER_1_FOUNDATIONAL/03_Landmark_Campus_Panorama_Stitcher/scripts/benchmark.py --seed 2026 --scenes 24`, then `--scenes 12 --overlap-min 0.12 --overlap-max 0.25 --max-rotation 12` | Reproduced exactly for the feather blend, which is what the README table quotes. The committed result files were stale: they still held the ORB-era run (mean reprojection 1.365 px, PSNR 27.0 dB), so both blends were re-measured on the current reciprocal-SIFT code and the files now hold those runs. Multi-band: 31.66 dB and 0.964 SSIM on the main suite, 27.85 dB and 0.892 on the stress suite |
| 05 | Generated 12 clean and 24 captured sheets at 100 % question accuracy with review rates 3.12 % and 3.96 %, and 30 third-party photographs: 30 detected, 26 correctly rectified, 25 correctly oriented | `TIER_1_FOUNDATIONAL/05_Automated_Bubble_Sheet_Exam_Grader/evaluation/run_evaluation.py --only generated --eval-sheets 24 --clean-sheets 12`, then `--only real --real-dir <fetched>` | Reproduced exactly: 480/480 and 960/960 questions correct, 47/47 blanks, 38/38 double marks, review rates 3.12 % and 3.96 %, and 30/30 detected with 26/30 and 25/30, found by markers 5, outline 15, bright page 10. Runtime 0.76 s and 1.153 s against the committed 0.76 s and 1.20 s |
| 06 | 60 real frames: 44 detected, 12 within 8 px, mean 120.02 px, IoU 0.7059, 1.041 s/frame | `TIER_1_FOUNDATIONAL/06_Sports_Court_Line_Detector_Top_Down_Tactical_View/scripts/evaluate_real.py --dataset <tennis> --clips 30 --frames-per-clip 2` | Reproduced exactly before any change was attempted |
| 09 | 40 receipts, 370 lines, tilt 1.415 to 0.267 deg, CER 0.1493 to 0.1281 | `TIER_2_INTERMEDIATE/09_Pilgrim_ID_Luggage_Tag_Rectifier/scripts/fetch_cord.py --receipts 40` then `TIER_2_INTERMEDIATE/09_Pilgrim_ID_Luggage_Tag_Rectifier/scripts/evaluate_real_rectification.py` | Reproduced exactly; the fetch needed a missing dependency that is now declared |
| 10 | EXIF-time pipeline: 10.25 stops of valid dynamic range, +0.62 over the best single frame, radiance RMSE 0.11 stops, PSNR 34.40 dB | `TIER_2_INTERMEDIATE/10_Multi_Exposure_HDR_Fusion/scripts/benchmark.py --scenes 30 --seed 20261220 --width 320 --height 240` | The current pipeline reproduced to six decimals. The naive baseline row moves with the OpenCV version: it was recorded on 4.10.0 and re-ran on 5.1.0, giving PSNR 13.32 against 12.76 dB and 2.74 against 2.72 stops. The comparison the README draws is unchanged |
| 11 | Per-stage ISP metrics on a 320x240 synthetic scene | `TIER_2_INTERMEDIATE/11_Build_Your_Own_ISP_Demo/src/cli.py evaluate --out <tmp> --seed 7` | 53 of 54 metric values identical; the one difference is the timing field |
| 12 | Five real photographs, three with markers, 36 markers | `TIER_2_INTERMEDIATE/12_AR_Museum_Campus_Exhibit_Guide/src/main.py detect data/real_images` | Reproduced exactly: 13 + 17 + 0 + 0 + 6 |
| 14 | Test accuracy 0.9345 on the AHCD test split | Ten-epoch training and `TIER_3_ADVANCED/14_Arabic_OCR_Character_Word_Classifier/src/evaluate.py` from a clean environment | 0.9473, within about one point on the same split |
| 15 | In-domain frame accuracy 0.808 and AUC 0.898, cross-generator 0.676, cross-tampering 0.507, video-level 0.830 / 0.723 / 0.500 | `TIER_3_ADVANCED/15_Deepfake_Face_Swap_Frame_Detector/src/build_dataset.py`, then `TIER_3_ADVANCED/15_Deepfake_Face_Swap_Frame_Detector/src/train.py --epochs 15`, then `TIER_3_ADVANCED/15_Deepfake_Face_Swap_Frame_Detector/src/evaluate.py`, on 300 base identities instead of the documented 900 | Ran end to end from the public UTKFace mirror with no account. Reduced set: in-domain frames 0.796 / AUC 0.854, cross-generator 0.735 / 0.787, cross-tampering 0.525 / 0.537, control 0.5125 / 0.509; video level 0.792, 0.745, 0.521 against majorities 0.787, 0.745, 0.521. Direction matches the committed run, magnitude is lower with a third of the data. Video accuracy sits at the majority rate in every family, which the committed table also shows |
| 17 | MAE 76.2 on 182 ShanghaiTech part A test images | Documented 1,500-step training and `TIER_3_ADVANCED/17_Hajj_Umrah_Crowd_Density_Estimator/src/evaluate.py` | 82.8, within about 9 %; the deterministic baseline reproduced to 0.05 |
| 18 | Accuracy 0.9783, AUC 0.9978 on the 875-image test split | Documented four-epoch training and `TIER_3_ADVANCED/18_Medical_Imaging_Screening_Classifier/src/evaluate.py` | 0.9771 and 0.9977; every quality metric within 0.005 |

The re-runs used a fresh virtual environment built from each project's `requirements.txt`. Project 10 records the interpreter and library versions inside its own result file, which is how the OpenCV difference above became visible: its committed record was made on OpenCV 4.10.0 while the requirements now pin 5.1.

## Claims that are documented rather than reproducible

- **Project 16, vehicle classification.** The numbers are real but the labelling and training
  scripts behind them are not in the repository. `TIER_3_ADVANCED/16_Cairo_Junction_Vehicle_Counter_Classifier/docs/methodology.md` and the README say so.
- **Project 08.** Every size number is synthetic; no licensed real photograph set was found.
- **Project 15.** Nothing downstream of the dataset build can be claimed while UTKFace's terms
  block the run.

## What this audit changed

Three claims turned out to point at files that do not exist: project 06's fetch script, project
16's classification scripts and project 05's provenance file. The numbers were unaffected; the
references were wrong, and are corrected.

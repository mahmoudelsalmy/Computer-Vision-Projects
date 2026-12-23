# Claim audit

Every project makes numeric claims in its README. This file records which of those claims were
re-run and what came back, so a reader can tell a verified number from a quoted one.

Method: run the command the README names, in a clean virtual environment, and compare the output
with the committed record. Where a claim could not be re-run, it says why.

| Project | Claim | How it was checked | Result |
| --- | --- | --- | --- |
| 06 | 60 real frames: 44 detected, 12 within 8 px, mean 120.02 px, IoU 0.7059, 1.041 s/frame | `TIER_1_FOUNDATIONAL/06_Sports_Court_Line_Detector_Top_Down_Tactical_View/scripts/evaluate_real.py --dataset <tennis> --clips 30 --frames-per-clip 2` | Reproduced exactly before any change was attempted |
| 09 | 40 receipts, 370 lines, tilt 1.415 to 0.267 deg, CER 0.1493 to 0.1281 | `TIER_2_INTERMEDIATE/09_Pilgrim_ID_Luggage_Tag_Rectifier/scripts/fetch_cord.py --receipts 40` then `TIER_2_INTERMEDIATE/09_Pilgrim_ID_Luggage_Tag_Rectifier/scripts/evaluate_real_rectification.py` | Reproduced exactly; the fetch needed a missing dependency that is now declared |
| 11 | Per-stage ISP metrics on a 320x240 synthetic scene | `TIER_2_INTERMEDIATE/11_Build_Your_Own_ISP_Demo/src/cli.py evaluate --out <tmp> --seed 7` | 53 of 54 metric values identical; the one difference is the timing field |
| 12 | Five real photographs, three with markers, 36 markers | `TIER_2_INTERMEDIATE/12_AR_Museum_Campus_Exhibit_Guide/src/main.py detect data/real_images` | Reproduced exactly: 13 + 17 + 0 + 0 + 6 |
| 14 | Test accuracy 0.9345 on the AHCD test split | Ten-epoch training and `TIER_3_ADVANCED/14_Arabic_OCR_Character_Word_Classifier/src/evaluate.py` from a clean environment | 0.9473, within about one point on the same split |
| 17 | MAE 76.2 on 182 ShanghaiTech part A test images | Documented 1,500-step training and `TIER_3_ADVANCED/17_Hajj_Umrah_Crowd_Density_Estimator/src/evaluate.py` | 82.8, within about 9 %; the deterministic baseline reproduced to 0.05 |
| 18 | Accuracy 0.9783, AUC 0.9978 on the 875-image test split | Documented four-epoch training and `TIER_3_ADVANCED/18_Medical_Imaging_Screening_Classifier/src/evaluate.py` | 0.9771 and 0.9977; every quality metric within 0.005 |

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

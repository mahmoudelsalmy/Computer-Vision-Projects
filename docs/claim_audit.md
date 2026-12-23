# Claim audit

Every project makes numeric claims in its README. This file records which of those claims were
re-run and what came back, so a reader can tell a verified number from a quoted one.

Method: run the command the README names, in a clean virtual environment, and compare the output
with the committed record. Where a claim could not be re-run, it says why.

| Project | Claim | How it was checked | Result |
| --- | --- | --- | --- |
| 06 | 60 real frames: 44 detected, 12 within 8 px, mean 120.02 px, IoU 0.7059, 1.041 s/frame | `scripts/evaluate_real.py --dataset <tennis> --clips 30 --frames-per-clip 2` | Reproduced exactly before any change was attempted |
| 09 | 40 receipts, 370 lines, tilt 1.415 to 0.267 deg, CER 0.1493 to 0.1281 | `scripts/fetch_cord.py --receipts 40` then `scripts/evaluate_real_rectification.py` | Reproduced exactly; the fetch needed a missing dependency that is now declared |
| 11 | Per-stage ISP metrics on a 320x240 synthetic scene | `src/cli.py evaluate --out <tmp> --seed 7` | 53 of 54 metric values identical; the one difference is the timing field |
| 12 | Five real photographs, three with markers, 36 markers | `src/main.py detect data/real_images` | Reproduced exactly: 13 + 17 + 0 + 0 + 6 |
| 14 | Test accuracy 0.9345 on the AHCD test split | Ten-epoch training and `src.evaluate` from a clean environment | 0.9473, within about one point on the same split |
| 17 | MAE 76.2 on 182 ShanghaiTech part A test images | Documented 1,500-step training and `src/evaluate.py` | 82.8, within about 9 %; the deterministic baseline reproduced to 0.05 |
| 18 | Accuracy 0.9783, AUC 0.9978 on the 875-image test split | Documented four-epoch training and `src/evaluate.py` | 0.9771 and 0.9977; every quality metric within 0.005 |

## Claims that are documented rather than reproducible

- **Project 16, vehicle classification.** The numbers are real but the labelling and training
  scripts behind them are not in the repository. `docs/methodology.md` and the README say so.
- **Project 08.** Every size number is synthetic; no licensed real photograph set was found.
- **Project 15.** Nothing downstream of the dataset build can be claimed while UTKFace's terms
  block the run.

## What this audit changed

Three claims turned out to point at files that do not exist: project 06's fetch script, project
16's classification scripts and project 05's provenance file. The numbers were unaffected; the
references were wrong, and are corrected.

# Dataset sources: Project 06 (Sports Court Line Detector)

## Real dataset

- **Name:** Tennis court keypoint detection dataset (`zakariaelghazi/tennis-court-keypoint-detection`).
- **Official source:** https://www.kaggle.com/datasets/zakariaelghazi/tennis-court-keypoint-detection.
- **Licence:** CDLA-Permissive-1.0, as recorded on the dataset listing.
- **Size:** 2,211 valid annotated frames after integrity checks.
- **Classes / annotations:** 14 court keypoints per frame, mapped to the project's doubles-court model.
- **Why it fits:** broadcast frames of real courts with camera motion, which is the hard case for a line detector.
- **Fetch:** manual download from the dataset page, unpacked so that it holds `images/valid/*.jpg`
  and `labels/valid/*.txt`. There is no fetch script: the dataset needs a Kaggle account, so the
  documented route is `python scripts/evaluate_real.py --dataset <root> --split valid`, described
  in `docs/real-data.md`.
- **Limitations:** measured result is 12 usable homographies from 60 frames, mean corner error 120.0 px. The failure mode is selecting the singles court, and the three attempted fixes were measured and reverted. The synthetic benchmark remains separate.
- **Committed data:** none.

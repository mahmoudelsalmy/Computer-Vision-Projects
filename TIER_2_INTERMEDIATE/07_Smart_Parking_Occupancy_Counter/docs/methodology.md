# Methodology and evaluation protocol

## Problem

A fixed camera watches a parking lot. The task is to report, per frame and per
bay, whether the bay is occupied, and to keep that report stable over time.

## Bay geometry

A bay is a closed polygon with a stable id. On the PKLot evaluation the polygons
come from the dataset's per-frame space boxes: because each camera is static,
the same space lands on almost the same pixels in every frame, so boxes are
clustered by centre distance (10 px tolerance) using only camera-days whose
role is `calibration` or `geometry`; each cluster becomes one quadrilateral
from its median box. Evaluation camera-days are excluded from ROI construction
to prevent geometry leakage. Bays are ordered top to bottom and left to right
and named `bay_001`, `bay_002`, ...

Bay polygons come only from camera-days whose role is `calibration` or `geometry`,
i.e. frames that are not part of any reported evaluation; clustering the boxes
of the evaluated frames would fit the geometry to the labels being predicted.

Ground truth per frame is the category of the annotation box that falls on a bay
(nearest box within the same 10 px tolerance). A frame without a box for a bay
leaves that bay-frame unlabelled, and unlabelled bay-frames are excluded from
every metric rather than counted as empty.

## Features

Computed once per frame and reused for every bay:

- Canny edges (60, 140) and the share of edge pixels inside the bay
  (`edge_density`);
- Sobel magnitude and its mean inside the bay (`gradient_mean`);
- grayscale standard deviation (`intensity_std`);
- 90th grayscale percentile (`intensity_p90`).

An empty bay keeps its painted outline, expansion joints and asphalt texture; a
parked vehicle replaces most of that structure with a smooth body panel. The
four features capture that difference from complementary angles, and all of them
are explainable and parameter-free.

## Score and decision

`LinearScoreModel` is a logistic-linear combination of the standardised features.
It is fitted by Newton iterations with L2 shrinkage (1e-3) on a labelled
calibration sequence, and shipped in `models/score_model.json` together with the
decision threshold. The threshold and polarity are chosen on the same sample by
maximising balanced accuracy over 400 candidate cut points, which makes the
decision insensitive to class balance in the calibration day.

No test sequence contributes to fitting. Cross-camera results use the PUCPR
detector unchanged; the per-camera section calibrates on one day and evaluates on
another day of the same camera.

## Temporal smoothing

Per bay, a deque of the last `window` raw decisions plus the current state.
`margin` is the signed distance from the threshold in units of the calibration
score standard deviation.

- `abs(margin) < hysteresis`: ignore the frame (dead band).
- `hysteresis <= abs(margin) < strong_margin`: switch only if at least
  `min_votes` of the window's raw decisions agree with the switch.
- `abs(margin) >= strong_margin`: switch immediately.

Defaults `window=5`, `min_votes=3`, `hysteresis=0.1`, `strong_margin=0.5`.
The fast path exists because a pure vote lags every real change; on 5-minute
sample intervals whole rows of bays change in one sample and a pure vote cost
about 4 accuracy points. The settings are in frames, not seconds.

## Metrics

All metrics are computed on frames after the smoothing warm-up
(`window - 1` frames), so raw and smoothed decisions are compared on identical
bay-frames.

- **Accuracy**: correct decisions over labelled bay-frames (smoothed decisions
  unless a column says raw).
- **Balanced accuracy**: mean of occupied recall and empty recall.
- **Precision / recall (occupied)**: standard definitions with occupied as the
  positive class.
- **False-flip rate**: over consecutive frames, the share of bay transitions
  where the prediction changed while the ground truth did not, restricted to
  transitions inside a stretch of at least one window of unchanged ground truth
  (so the smoother is not punished for catching up with a real change).
- **Ground-truth change detection**: for each ground-truth change, whether the
  raw decision is correct in the change frame and whether the smoothed decision
  is correct within one window.
- **Per-bay accuracy**: accuracy computed separately for each bay, then averaged
  (mean, median, minimum) to expose bays that are systematically wrong.

## Reproducing

```
python scripts/fetch_pklot.py     # 320 frames, ~99 MB, not committed
python scripts/prepare_pklot.py   # rois.json + ground_truth.json per camera
python scripts/evaluate.py        # calibration, metrics, examples
python -m pytest tests -q         # 46 tests, no data needed
```

`scripts/evaluate.py` writes `models/score_model.json`,
`data/input/pklot/calibration_sample.json` and everything under
`docs/results/`.

# 07. Smart Parking Occupancy Counter

Occupancy estimation for a fixed parking-lot camera: each bay is a polygon, each
frame yields a small set of handcrafted features per bay, a calibrated linear
score turns those features into an occupancy decision, and a temporal smoother
keeps a single noisy frame from flipping a bay. The output is an annotated video
plus a per-bay occupancy timeline.

The numbers in [Results](#results) come from labelled PKLot footage, not from
synthetic data.

## Pipeline

1. **Bay ROIs** (`src/parking_occupancy/rois.py`). Each bay is a closed polygon
   in image coordinates with a unique id. Polygons are validated on load: at
   least three points, finite coordinates, a minimum area, and at least partial
   overlap with the frame.
2. **Per-bay features** (`features.py`). One pass per frame prepares the
   grayscale image, its Canny edge map and its Sobel magnitude; each bay then
   costs a handful of masked reductions. Features: edge density (share of Canny
   edge pixels inside the bay), mean gradient magnitude, grayscale standard
   deviation, and the 90th intensity percentile.
3. **Occupancy score and threshold** (`scoring.py`, `classify.py`). A
   logistic-linear score over the standardised features, fitted once on a
   labelled calibration sequence and shipped as `models/score_model.json`. The
   decision threshold and its polarity are chosen on the same sample by
   maximising balanced accuracy, so a lot that is 90 % full cannot be "solved"
   by always answering occupied.
4. **Temporal smoothing** (`smoothing.py`). Rolling vote plus a decisive-margin
   fast path; see below.
5. **Outputs** (`annotate.py`, `timeline.py`). Annotated frames and video,
   per-bay CSV or JSON timeline, and a per-frame occupancy rate.

## Temporal smoothing

## Overview

Counts occupied bays in a fixed-camera car park. Per-bay handcrafted features are combined by
a fitted linear score and smoothed over time, then evaluated against the PKLot ground truth.

## Problem statement

Occupancy changes slowly compared with frame rate, and a single frame is easily fooled by a
shadow, a wet patch or a passing car. The problem is therefore as much temporal as spatial, and
the evaluation has to be per bay rather than per frame.

## Objectives

- Derive per-bay regions of interest from the sequence itself.
- Classify each bay per frame with handcrafted features and a fitted score.
- Smooth decisions over time to remove flicker.
- Report per-bay accuracy, balanced accuracy and flip rate, not just a frame average.

## Algorithms

Per-bay appearance features, a linear score fitted on labelled bay-frames, and temporal
smoothing over a short window. The balanced accuracy and the flip rate are reported separately
because the class balance is uneven and a raw accuracy hides that.

## System architecture

`src/` holds ROI derivation, features, scoring and smoothing. `scripts/` fetches PKLot,
prepares the sequence and runs the evaluation.

The README of this project always required temporal smoothing; the baseline had
none. The smoother keeps a per-bay window of the last `window` raw decisions and
changes a bay's state under three rules, using the score margin (distance from
the threshold in units of the calibration score standard deviation):

| condition | behaviour |
| --- | --- |
| `abs(margin) < hysteresis` (0.1 σ) | frame is too close to the threshold to count; the bay keeps its state |
| `hysteresis <= abs(margin) < strong_margin` (0.5 σ) | ambiguous: the state changes only when `min_votes` of the last `window` raw decisions agree |
| `abs(margin) >= strong_margin` | decisive: the state follows the frame immediately |

Defaults: `window=5`, `min_votes=3`, `hysteresis=0.1`, `strong_margin=0.5`.

Why this shape: a plain majority vote suppresses one-frame noise but also lags
every real change, and on this footage (frames 5 minutes apart) a 5-frame vote
alone costs about 4 accuracy points because whole rows of bays change in a
single sample. The decisive-margin fast path keeps the vote for the ambiguous
cases, where the score sits near the threshold, and follows clear evidence at
once. `window` is expressed in frames, so choose it from the sampling interval:
5 frames is 25 minutes at a 5-minute sample and 0.2 s at 25 fps.

## Data

[PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) (Almeida et
al., *Expert Systems with Applications* 42(11), 2015), CC BY 4.0: 12,416
annotated 1280x720 frames from three static cameras, each frame labelling every
parking space with a box and an occupied/vacant category.

`scripts/fetch_pklot.py` downloads a fixed subset (8 camera-days, 320 frames,
about 99 MB) from the Hugging Face mirror
[`dronefreak/PKLot`](https://huggingface.co/datasets/dronefreak/PKLot), which
republishes the official full-frame images with annotations under the same
licence. No dataset is committed; `data/input/` is ignored.

`scripts/prepare_pklot.py` turns the annotations into fixed bay ROIs and
per-frame ground truth: boxes are clustered across frames by centre distance
(each camera never moves, so a bay sits at the same place in every frame), each
cluster becomes one quadrilateral ROI from its median box, and each frame's
label for a bay is the category of the box that lands on it. 99.2-99.9 % of
bay-frames end up labelled; the remainder are frames where the annotation has no
box for that bay.

The bay polygons are built only from camera-days that take no part in the
reported evaluation. Measuring a bay outline on the frames the detector is then
scored on is evaluation leakage: the outline would be fitted to the very boxes
whose labels are being predicted. `prepare_pklot.py` therefore clusters boxes
from sequences whose role is `calibration` or `geometry`, and refuses to build
ROIs for a camera that has neither. The geometry frames are `pucpr_2012-09-12`
(12 frames, with the `pucpr_2012-09-17` calibration day), `ufpr04_2013-01-16`
(12) and `ufpr05_2013-03-05` (12); none of them is evaluated, and each is a
different camera-day from the ones in the tables below.

Downloaded subset (356 frames, 99 MB; `*` marks the geometry-only days):

| camera | sequences | frames | bays |
| --- | --- | --- | --- |
| PUCPR | 2012-09-17 sunny (calibration), 2012-09-20 sunny, 2012-10-29 sunny, 2012-09-12 sunny * | 132 | 100 |
| UFPR04 | 2013-01-17 sunny, 2013-01-20 cloudy, 2013-01-21 sunny, 2013-01-16 sunny * | 132 | 28 |
| UFPR05 | 2013-03-12 cloudy, 2013-04-14 sunny, 2013-03-05 cloudy * | 92 | 40 |

## Results

Detector calibrated on `pucpr_2012-09-17_sunny` (3,998 labelled bay-frames,
66.7 % occupied), threshold `0.150` on the score, polarity `>`, score scale
`5.60`. Metrics are computed on the frames after the smoothing warm-up; the
false-flip rate counts prediction changes during stretches where the ground
truth did not change for at least one smoothing window.

Every number below was re-measured after the bay polygons were rebuilt from
geometry-only camera-days (see [Data](#data)). The earlier revision clustered
the polygons over all downloaded frames of each camera, including the evaluated
ones. Rebuilding them from frames outside the evaluation changed nothing that
this table reports: accuracy, balanced accuracy, precision, recall and
false-flip rates are identical to four decimal places, and the fitted weights,
threshold and score scale differ only in the last few bits of float arithmetic.
That is the honest outcome of the fix, not a reason to skip it: the leakage was
in how the geometry was obtained, and the measured result is unchanged.

### Same camera, held-out days

| sequence | bays | acc. raw | acc. smoothed | balanced acc. | precision (occupied) | recall (occupied) | false flips raw | false flips smoothed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pucpr_2012-09-20_sunny | 100 | 0.9277 | 0.9098 | 0.8474 | 0.8985 | 0.9869 | 3.85 % | 1.99 % |
| pucpr_2012-10-29_sunny | 100 | 0.9250 | 0.9150 | 0.8374 | 0.9076 | 0.9883 | 2.20 % | 0.95 % |
| **all** | 200 | **0.9263** | **0.9124** | **0.8428** | **0.9031** | **0.9876** | **3.02 %** | **1.47 %** |

Over both days: 583 ground-truth occupancy changes, of which the raw decisions
catch 526 in the change frame and the smoothed decisions catch 503 within one
window. Smoothing halves the false-flip rate and costs 1.4 accuracy points,
because a bay that changes state is held for up to three frames while the vote
fills.

### Cross camera, same detector

The same detector on the other two cameras, which it was never calibrated on.
Both lots look different (bay size, viewpoint, paint marks), so this measures
domain shift rather than the pipeline's ceiling.

| sequence | bays | acc. raw | acc. smoothed | balanced acc. | precision | recall | false flips raw | false flips smoothed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ufpr04_2013-01-17_sunny | 28 | 0.9085 | 0.8673 | 0.8376 | 0.8557 | 0.7413 | 5.97 % | 2.09 % |
| ufpr04_2013-01-20_cloudy | 28 | 0.9841 | 0.9950 | n/a | n/a | n/a | 2.65 % | 0.20 % |
| ufpr04_2013-01-21_sunny | 28 | 0.8852 | 0.8423 | 0.6551 | 0.9566 | 0.8707 | 7.34 % | 3.12 % |
| ufpr05_2013-03-12_cloudy | 40 | 0.9895 | 0.9853 | 0.4993 | 0.9867 | 0.9986 | 0.00 % | 0.16 % |
| ufpr05_2013-04-14_sunny | 40 | 0.5965 | 0.5708 | 0.5981 | 0.5204 | 0.9910 | 3.61 % | 0.90 % |
| **all** | 164 | **0.8607** | **0.8410** | **0.8251** | **0.8144** | **0.9351** | **3.37 %** | **1.07 %** |

`ufpr04_2013-01-20_cloudy` is an empty lot all day (no occupied bay in any
frame), so precision and recall are undefined there and the high accuracy only
says the detector stayed quiet. `ufpr05_2013-03-12_cloudy` is 89 % occupied and
`ufpr05_2013-04-14_sunny` is 60 % occupied with long shadows across the bays;
their balanced accuracies (0.50 and 0.60) show that the cross-camera detector
leans on the majority class. Per-camera calibration fixes most of that:

### Per-camera calibration

Calibrated on one day of the same camera, evaluated on another day of it.

| calibration day | evaluated day | bays | acc. raw | acc. smoothed | precision | recall | false flips raw | false flips smoothed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ufpr04_2013-01-17_sunny | ufpr04_2013-01-21_sunny | 28 | 0.9481 | 0.9311 | 0.9539 | 0.9733 | 1.49 % | 0.82 % |
| ufpr05_2013-04-14_sunny | ufpr05_2013-03-12_cloudy | 40 | 0.9699 | 0.9671 | 0.9942 | 0.9723 | 1.75 % | 0.88 % |

Calibrating on the camera you deploy on is the intended workflow; the CLI
supports it with `--calibration`.

### Artefacts

| file | content |
| --- | --- |
| `docs/results/metrics.json` | every number above, per sequence and aggregate |
| `docs/results/per_bay_metrics.csv` | accuracy, precision and recall per bay |
| `docs/results/annotated_sequence.mp4` | annotated `pucpr_2012-09-20_sunny`, 40 frames at 2 fps |
| `docs/results/frames/*.jpg` | four annotated stills from the same sequence |
| `docs/results/timeline_example.csv` | per-bay occupancy timeline for that sequence |
| `docs/results/timeline_map.png` | ground truth against prediction, bay by bay over time |

## Reproduce

```bash
python -m pip install -r requirements.txt

# data (about 99 MB, not committed)
python scripts/fetch_pklot.py
python scripts/prepare_pklot.py

# calibration, evaluation, example outputs
python scripts/evaluate.py
```

Run the counter on a frame folder or a video:

```bash
python src/main.py \
    --frames-dir data/input/pklot/pucpr_2012-09-20_sunny/frames \
    --rois data/input/pklot/PUCPR/rois.json \
    --out-video data/output/annotated.mp4 \
    --out-timeline data/output/timeline.csv
```

On a new camera, define the bay polygons once (any JSON list of
`{"bay_id": ..., "polygon": [[x, y], ...]}`), then calibrate from a labelled
sample of that camera:

```bash
python src/main.py --video data/input/lot.mp4 --rois data/input/rois.json \
    --calibration data/input/calibration_sample.json --save-model models/my_lot.json
```

## Tests

```bash
python -m pytest tests -q
```

46 tests, no downloaded data required: per-bay feature extraction on synthetic
frames, occupied-versus-empty classification, smoothing that suppresses a
single-frame flip while still tracking a real change, decisive-margin switching,
invalid polygons, empty and unreadable frames, unreadable video input, ROI
loading and round-trip, score-model fitting and detector file round-trip, and
timeline/CLI behaviour.

## Limitations

- **Lighting and shadows.** Long shadows and low sun change gradient statistics
  inside a bay; the sunny UFPR05 day with heavy shadows is the worst sequence in
  the evaluation (accuracy 0.57). There are no night sequences in this subset.
- **Partial occlusion by neighbouring vehicles.** A bay ROI is the annotated
  space box, so a vehicle parked over the line intrudes into its neighbour's
  box, and a car straddling two bays is counted twice.
- **Boxes, not painted polygons.** PKLot annotations are axis-aligned boxes
  around each space. The pipeline supports arbitrary polygons, but the reported
  numbers are measured with box ROIs.
- **Sampling interval.** The evaluation frames are 5 minutes apart. Smoothing
  parameters are in frames, so they must be re-set for a different frame rate.
- **Domain shift.** A detector calibrated on one camera loses 5-7 accuracy
  points on another; calibrate per camera.
- **Edge and texture features only.** A vehicle that matches the asphalt texture
  (dark car on dark asphalt at dusk) is invisible to this feature set; there is
  no vehicle detector and no learned model of car appearance.
- **Threshold calibration needs labelled data.** One labelled camera-day is
  enough, but it is required; `models/score_model.json` is fitted on PUCPR and
  transfers only approximately.

## Layout

```
src/main.py                     CLI entry point
src/parking_occupancy/rois.py       bay polygons, validation, IO
src/parking_occupancy/features.py   per-bay feature extraction
src/parking_occupancy/scoring.py    linear score model, detector file
src/parking_occupancy/classify.py   threshold classifier and calibration
src/parking_occupancy/smoothing.py  rolling vote with hysteresis and fast path
src/parking_occupancy/pipeline.py   frame -> per-bay observations
src/parking_occupancy/annotate.py   overlay drawing
src/parking_occupancy/timeline.py   CSV/JSON timeline recording
src/parking_occupancy/cli.py        argument parsing and IO loops
scripts/fetch_pklot.py          download the labelled subset
scripts/prepare_pklot.py        annotations -> ROIs + ground truth
scripts/evaluate.py             calibration, metrics, example outputs
models/score_model.json         calibrated detector (weights + threshold)
tests/                          pytest suite on synthetic frames
docs/methodology.md             design notes and evaluation protocol
docs/results/                   measured results and example outputs
```

## Responsible use

Use footage you are entitled to use, and check local rules before pointing a
camera at a parking area. Occupancy counts are estimates: do not use them for
enforcement, billing or safety decisions without independent verification.

## Future improvements

- One sequence and 40 bays: a second car park would test whether the fitted score transfers.
- Balanced accuracy of 0.7756 shows the class imbalance is not fully handled.
- Night-time and heavy-rain frames are not represented in the evaluated subset.

## References

- PKLot parking-lot database: https://web.inf.ufpr.br/vri/databases/parking-lot-database/
- Dataset sources and licence position: `docs/dataset_sources.md`
- Measured results: `docs/results/metrics.json`

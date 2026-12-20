# Methodology and experiment log

This file records how the pipeline was built, what was measured at each step and
why the parameters ended up where they are. Every number here was produced by
the committed scripts on the dataset described in the README.

## 1. Data

Source: Kaggle `aryashah2k/highway-traffic-videos-dataset`, which is the UCSD
traffic database (I-5 southbound at 188th St, Seattle, 5-6 August 2004, camera
courtesy WSDOT). `scripts/fetch_dataset.py` downloads it with the public Kaggle
HTTP API, extracts it and writes `docs/results/dataset_summary.json`.

What it contains (measured, not assumed):

- 254 AVI clips, all 320x240 at 10 fps, 47-54 frames each, 5.3 s mean.
- Per-clip traffic state: light 165, medium 45, heavy 44.
- Per-clip weather: clear 51, overcast 125, rain 78.
- No per-vehicle bounding boxes, tracks or vehicle-type labels.
  `traffic_patches.mat` is 48x48 road-texture patches.
- The first frame of every clip is corrupt (the archive README warns about it),
  which is why every command uses `--skip-frames 1`.

Consequence: both the counting and the classification ground truth had to be
created here. The dataset is not committed; `data/input/` is ignored.

## 2. Detection

MOG2 background subtraction, primed with the first frame of the clip. Choices
that were measured rather than guessed:

- **Shadow detection off.** With it on, the same frame produced 8 detections
  instead of 16: this footage is overcast, the vehicles are dark and the shadow
  mask covered most of the box.
- **No dilation.** One or two dilation iterations merged adjacent vehicles in
  the near lanes into a single blob, which is worse than a fragmented detection
  because it creates a phantom wide vehicle.
- **Opening 3x3, closing 5x5.** Removes lane-marking noise without eroding a
  20x14 px car.
- **Contour filters.** Area 60-20000 px, minimum width and height, aspect ratio
  0.7-2.8 and a fill ratio, which rejects thin streaks from lane markings.

## 3. Tracking

The original baseline treated detections as a set of centroids. That cannot
distinguish "one vehicle seen twice" from "two vehicles", so it double counts on
fragmentation and loses a vehicle the moment the background model drops it for a
frame. The tracker here adds identity:

- Cost = 0.85 * normalised centre distance + 0.15 * (1 - IoU), solved with the
  Hungarian algorithm. Pure IoU was tried first and fragmented a 14x10 px car
  moving 5 px per frame, because consecutive boxes barely overlap at that scale.
- Gate 0.7, `min_hits` 2, coast up to 20 frames, constant-velocity prediction
  with smoothing 0.4.
- Tracks that leave the image are retired. Without that check a coasting track
  kept predicting a box hundreds of pixels outside the frame for 20 frames,
  where it competed with real detections and could be counted as a crossing.

## 4. Counting

A crossing is recorded once per track, when the centroid leaves a dead band
around the line on the far side, in the configured direction. Two details matter:

- **The dead band is 15% of the box height, minimum 3 px.** Half the box height
  (the first attempt) demands about 30 px of travel on either side, which loses
  any vehicle whose track ends just after the line. Measured centroid jitter for
  a tracked box is 1-2 px per frame, so a 4-5 px band absorbs the noise on its
  own.
- **A track first seen past the line is not counted.** This is what stops a
  vehicle that was lost and re-acquired from being counted twice, at the cost of
  missing vehicles whose track only forms above the line.

### Fragment stitching

The obvious repair for that last case is to stitch: keep recently retired tracks
for a few frames, and when a new track appears above the line, count it as the
continuation of a track retired below the line within `stitch_window` frames and
`stitch_distance` pixels. `--stitch-window` turns it on, the counter records
whether an event was stitched, and `tests/test_stitching.py` covers the guards.

Measured on the same six clips: 28 counted, 23 TP, 5 FP, 34 missed (-50.9%,
recall 0.404). It recovers exactly one crossing out of 35 misses. The reason is
in the tracker, not the counter: an interrupted detection on this footage
usually leaves the track coasting for up to 20 frames rather than retiring it,
so the identity survives and the crossing is counted anyway. Retirement happens
mostly at the frame edges, where a stitch would be wrong. The default is
therefore `--stitch-window 0`, and the mechanism is reported as measured rather
than as an improvement.

## 5. Counting ground truth

`data/annotations/counting_gt.csv` lists every annotated crossing with the frame
at which the vehicle left the band around the line.

Protocol:

1. `scripts/make_line_strip.py` renders every frame of the clip as a strip
   showing only the 40 px band around the counting line (y = 148 to 188 at the
   default 0.70 line), with the frame number and the line drawn on it. At 10 fps
   a vehicle stays inside that band for roughly 10 frames, so a strip sampled at
   every frame cannot miss one.
2. Each vehicle that enters the band from below and leaves it above was recorded
   with the frame of the cell where it left.
3. Vehicles still inside the band in the last frame were excluded from both
   sides: their crossing is outside the analysed window.
4. A vehicle whose side could not be decided (for example a red car that fades
   out of the band without reappearing above it) was excluded.

Six clips were annotated, all light traffic: `01640` (10 crossings), `01673`
(6), `01675` (10), `01676` (8), `01677` (8) and `01680` (15), 57 crossings in
total. A seventh clip (`01638`, medium traffic) was attempted and dropped: with
five lanes of dense traffic in a 40 px band, a single annotator cannot decide
individual vehicles reliably, and a ground truth that is itself uncertain would
make the error figures meaningless.

Annotation uncertainty: repeat reads of the same clip varied by up to two
crossings on the denser clip. The reported error therefore carries roughly +/-2
crossings of annotation noise on top of the pipeline's own error.

Matching: a counted event is a true positive when an annotation falls within 5
frames of it (0.5 s at 10 fps, which absorbs the difference between leaving a
5 px band and leaving a 20 px band). `docs/results/counting_metrics.json` also
records the counts at +/-3 and +/-8 frames.

Result: 27 counted against 57 annotated (22 TP, 5 FP, 35 missed, -52.6%,
precision 0.815, recall 0.386), against a naive nearest-centre baseline that
counts 29 (-28).

## 6. Classification

No vehicle-type labels exist for this footage, so crops were labelled here:

1. `scripts/extract_crops.py` writes one crop per tracked vehicle, taken from the
   frame in which the track was largest, i.e. closest to the camera.
2. `scripts/make_contact_sheet.py` lays the crops out as numbered sheets with a
   `label_key.csv` mapping index to crop id, clip and box.
3. Each crop was labelled by inspection as `car`, `bus_truck` or `unclear`. The
   264 labels are 135 car, 25 bus_truck and 104 unclear; unclear crops are used
   in neither training nor evaluation, which is why the labelled set is small.
4. `data/annotations/split.json` splits by clip, not by crop, so no crop from a
   test clip can appear in training.
5. `scripts/train_classifier.py` fits the model; `scripts/evaluate_classification.py`
   reports accuracy, per-class precision/recall/F1, the confusion matrix and the
   majority-class baseline.

Measured: 113 training crops from 19 clips, 40 test crops from 10 clips. Test
accuracy 0.825 (33/40); majority baseline 0.825. Car precision 0.933 / recall
0.848; bus/truck precision 0.500 / recall 0.714; motorcycle support 0, so the
motorcycle class is present in the model but unvalidated.

Feature choice was driven by a measurement: raw box size does not separate the
two classes (median 37x29 px for cars, 38x32 px for trucks), because it mostly
measures distance from the camera. Dividing the box size by the expected size of
a car at the same image row does separate them (cars about 0.95x, trucks about
1.2x), so the perspective-normalised size is a feature and the raw size is not.

### Is the appearance information real, or is the model just guessing the
majority class?

Overall accuracy (0.825) equals the majority baseline exactly, which on its own
says the model could be doing nothing useful. Two further measurements settle
what it is actually doing:

- Balanced accuracy: 0.781 for the model against 0.500 for the majority
  baseline, driven by truck recall 0.714 (5 of 7) where the baseline scores 0.
- A one-feature control (`scripts/classification_ceiling.py`): predicting
  bus/truck from the perspective-normalised box height alone, threshold fitted
  on the training split and applied to the held-out split, scores 0.500. Box
  size alone is not enough.

So the appearance features do carry vehicle-type information, and the model uses
it; what it does not do is raise overall accuracy above the majority baseline,
because 33 of 40 test crops are cars and the model trades 5 cars for 5 trucks.
With 40 test crops one crop is worth 2.5 accuracy points, so the confidence
interval on 0.825 is about +/-12 points. The supported conclusion is that
vehicle type is only weakly separable at this resolution, not that the model is
useless and not that it has a measured overall-accuracy edge.

### Can it be pushed higher?

The headroom is in the labels, not the model: 104 of the 264 labelled crops were
marked unclear (too few pixels, or a box that merged two vehicles) and are
excluded from both training and evaluation, leaving 113 training crops. A larger
labelled set from more clips is the change that would move these numbers; a
bigger model on 113 crops would memorise them, which is what the training
accuracy of 1.000 already shows.

## 7. Tests

`python -m pytest tests -q` runs 43 tests on synthetic frames. The synthetic
clips are generated in `tests/conftest.py` with a lead-in of static frames,
because the background model needs about a dozen frames before a moving box is
segmented reliably - the same behaviour that shows up on the real footage.

## 8. Open work

- Recall on far-lane vehicles. The dominant failure is that small, low-contrast
  vehicles in the far lanes are detected intermittently, so the track that would
  carry them across the line never forms cleanly. Stitching (measured above)
  does not fix it because the identity usually survives the gaps. What would fix
  it is a detector with better recall on 10-15 px objects, or a per-lane
  counting rule with a line placed where each lane's vehicles are largest.
- More annotated clips. Six clips and 57 crossings is enough to see the failure
  mode clearly, but not enough to compare two detectors with confidence.
- A motorcycle example set, without which that class cannot be reported.
- Speed estimation from the same tracks, which needs a camera calibration that
  this dataset does not provide.

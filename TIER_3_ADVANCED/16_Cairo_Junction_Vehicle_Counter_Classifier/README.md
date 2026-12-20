# 16. Cairo Junction Vehicle Counter and Classifier

Detect moving vehicles in fixed-camera junction footage, track them, count how
many cross a virtual line and classify each counted vehicle as a car, a
bus/truck or a motorcycle.

Everything in this project is classical computer vision plus a small NumPy
classifier. The dataset is 320x240 CCTV, where a car is about 20x14 pixels; a
deep backbone would have nothing to learn from at that size without external
pretraining, so the project stays with methods whose behaviour can be measured
on the footage itself.

## Results

All numbers below were produced by the scripts in this repository on the
dataset described in the next section. Nothing is estimated.

### Counting accuracy

Six clips were annotated by hand (see `docs/methodology.md` for the protocol),
all light traffic: 01640, 01673, 01675, 01676, 01677 and 01680. The counting
line sits at 70% of the frame height and the counting direction is `up`, because
this camera looks down the road and traffic moves away from it.

| clip | frames | annotated | counted | TP | FP | missed | error | error % |
| ---- | ------ | --------- | ------- | -- | -- | ------ | ----- | ------- |
| 01640 | 47 | 10 | 6 | 5 | 1 | 5 | -4 | -40.0 |
| 01673 | 51 | 6 | 2 | 1 | 1 | 5 | -4 | -66.7 |
| 01675 | 52 | 10 | 5 | 5 | 0 | 5 | -5 | -50.0 |
| 01676 | 52 | 8 | 7 | 5 | 2 | 3 | -1 | -12.5 |
| 01677 | 52 | 8 | 4 | 3 | 1 | 5 | -4 | -50.0 |
| 01680 | 52 | 15 | 3 | 3 | 0 | 12 | -12 | -80.0 |
| total | 306 | 57 | 27 | 22 | 5 | 35 | -30 | -52.6 |

Precision 0.815, recall 0.386.

A counted event is matched to an annotation when the two frames are within 5
frames (0.5 s at 10 fps). At +/-3 frames the same run gives 19 TP, 8 FP and 38
missed; at +/-8 frames 24 TP, 3 FP and 33 missed (`docs/results/counting_metrics.json`).

Fragment stitching (a vehicle whose track is retired below the line and
reappears above it) was measured on the same six clips. It adds one true
positive and removes one miss (28 counted, 23 TP, 5 FP, 34 missed, -50.9%,
recall 0.404). The mechanism rarely fires, because an interrupted detection on
this footage usually leaves the track coasting rather than retiring it, so the
identity is kept and the crossing is counted anyway. Stitching is therefore off
by default and reported as measured, not as an improvement.

For comparison, a naive counter that links detections between consecutive
frames by nearest centre, with no track identity at all, counts 29 crossings on
the same six clips (57 annotated, -28). The tracking stage removes false events
but does not fix the dominant failure: vehicles that are never detected
consistently enough to form one track.

### Vehicle classification

The classifier was trained on 113 hand-labelled crops from 19 clips and
evaluated on 40 crops from 10 held-out clips (clip-level split, so no crop from
a test clip appears in training).

| class | support | precision | recall | F1 |
| ----- | ------- | --------- | ------ | -- |
| car | 33 | 0.933 | 0.848 | 0.889 |
| bus/truck | 7 | 0.500 | 0.714 | 0.588 |
| motorcycle | 0 | - | - | - |

Overall accuracy is 0.825 (33/40), which **equals** the majority-class baseline
of 0.825 (always "car"). On balanced accuracy, the measure that matters when
one class holds 33 of 40 samples, the model scores 0.781 against the baseline's
0.500, because it finds 5 of the 7 trucks (recall 0.714) that the baseline
misses entirely, at the cost of 5 cars reported as trucks
(`docs/results/classification_metrics.json`).

A one-feature control shows the appearance features are carrying that signal:
predicting "bus/truck" from the perspective-normalised box height alone, with
the threshold fitted on the training split, scores 0.500 on the held-out split
(`docs/results/classification_ceiling.json`). Box size by itself is not enough,
and the learned model does better than both that rule and the majority class on
balanced accuracy.

Read these numbers with the sample size in mind: 40 test crops means one crop is
worth 2.5 accuracy points, so the 95% confidence interval on 33/40 is roughly
+/-12 points. The claim the data supports is that vehicle type is only weakly
separable at 320x240 with 20x14 pixel cars, not that this model has a measured
edge in overall accuracy.

**The motorcycle class is not validated.** No motorcycle appears in the
annotated crops at all, so the class exists in the label set and in the model
but has no measured accuracy. Training accuracy is 1.000, which is a sign of how
few crops there are, not of quality.

### What the clips actually contain

`scripts/fetch_dataset.py` downloads and inspects the archive; it reports
`docs/results/dataset_summary.json`:

- 254 AVI clips, all 320x240, all 10 fps, 47 to 54 frames each (5.3 s mean),
  about 63 MB zipped and 89 MB extracted.
- Labels are per clip, not per vehicle: traffic state (light 165, medium 45,
  heavy 44) and weather (clear 51, overcast 125, rain 78).
- There are **no** per-vehicle bounding boxes, tracks or vehicle-type labels.
  `traffic_patches.mat` holds 48x48 road-texture patches, not vehicle crops.
- The footage is the UCSD traffic database: I-5 southbound at 188th St,
  Seattle, 5-6 August 2004, camera courtesy WSDOT. The first frame of every
  clip is corrupt, so every command below uses `--skip-frames 1`.

Counting and classification ground truth therefore had to be annotated here.
`data/annotations/counting_gt.csv` holds the counting annotations and
`data/annotations/crop_labels.csv` the 264 crop labels (135 car, 25 bus/truck,
104 unclear; unclear crops are excluded from both training and evaluation).

## Method

1. **Detection** (`src/vehicle_counter/detector.py`). MOG2 background
   subtraction with shadow detection off, no dilation, a 3x3 open and a 5x5
   close. Shadows are off because the vehicles are dark and shadow pixels
   otherwise swallow the boxes; dilation merges neighbouring cars into one
   blob. Contours are filtered by area (60 to 20000 px), width, height, aspect
   ratio and fill ratio.
2. **Tracking** (`src/vehicle_counter/tracker.py`). Hungarian assignment on a
   cost that mixes normalised centre distance (weight 0.85) with 1 - IoU, gated
   at 0.7. Tracks carry identity, age, hits and a constant-velocity model, coast
   for up to 20 frames without a detection, and are retired when they leave the
   image.
3. **Counting** (`src/vehicle_counter/counter.py`). Each track owns its side of
   the line. A crossing is recorded when the centroid leaves a dead band of 15%
   of the box height (minimum 3 px) on the far side, at most once per track, and
   only in the configured direction. A track first seen already past the line
   never counts, which is what stops a vehicle that was lost and re-acquired
   from being counted twice. Fragment stitching (`--stitch-window`) can attach
   such a fragment to a track retired below the line within a few frames; it is
   implemented, tested and measured, and it is off by default because it gained
   one crossing in six clips.
4. **Classification** (`src/vehicle_counter/classifier.py`). 100 features per
   crop: an 8x8 mean/std-normalised grayscale thumbnail, a coarse HOG on a
   16x16 copy, and geometry including box size divided by the expected size of
   a car at the same row. That last part is what makes size informative: raw
   boxes are 37x29 px for cars and 38x32 px for trucks, which separates nothing,
   while perspective-normalised size puts trucks at about 1.2x the expected car
   size and cars at about 0.95x. The model is multinomial logistic regression
   fitted with Adam and class-balanced weights.

## Commands

Setup:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Get the data (not committed):

```bash
python scripts/fetch_dataset.py --dest data/input/highway_traffic
```

Count one clip and save annotated stills:

```bash
python src/main.py data/input/highway_traffic/video/cctv052x2004080516x01640.avi \
    --no-video --direction up --skip-frames 1 --line-px 168 \
    --json docs/results/clip_01640.json \
    --stills 12,24,36 --stills-dir docs/results/01640 --crossing-stills 2
```

Measure counting accuracy against the annotations:

```bash
python scripts/evaluate_counting.py
```

Rebuild the classification dataset and re-measure it:

```bash
python scripts/extract_crops.py data/input/highway_traffic/video/*.avi \
    --out data/crops --line 0.70 --direction up
python scripts/make_contact_sheet.py --crop-dirs data/crops --out data/crops/sheets
# label the numbered crops in data/annotations/crop_labels.csv, then:
python scripts/train_classifier.py
python scripts/evaluate_classification.py
python scripts/classification_ceiling.py
```

Run the tests:

```bash
python -m pytest tests -q
```

## Tests

43 tests, all on synthetic frames, so they need neither the dataset nor a
network connection. They cover track association across frames, identity
survival across a detection gap, retirement of lost and off-screen tracks,
exactly-once crossing, jitter inside the dead band, direction filtering, tracks
first seen past the line, fragment stitching and its guards, contour filtering
by area/aspect/size, invalid and empty frames, unreadable input, missing files,
stills, and the CLI including its exit codes.

```
43 passed in 1.66s
```

## Output examples

`docs/results/01640/` and `docs/results/01673/` hold annotated frames from both
evaluated clips: the counting line, every live track with its id, class and
trail, the running count panel, and one still per counted crossing.

## Limitations

- **Recall is the weak point.** 35 of 57 annotated crossings were missed. The
  main causes are vehicles in the far lanes, which are only a few pixels across
  and are detected intermittently, so a track fragments and the fragment that
  continues above the line is a new track that by design does not count; and
  vehicles that cross in the last frames of a 5-second clip, before their track
  has cleared the dead band. Stitching recovered one of those 35.
- **Occlusion and shadows.** A vehicle hidden behind another, or merged with its
  neighbour by the foreground mask, loses its track. Shadows are deliberately
  ignored, which costs contrast on overcast and rainy clips.
- **Daylight only.** Every clip in this dataset was captured in daylight. Night
  footage, headlights and wet-road reflections are untested.
- **Camera motion.** The pipeline assumes a fixed camera. Any pan, tilt or
  vibration invalidates the background model.
- **Classification is at the majority baseline.** The labelled crops are too few
  and too imbalanced to claim more, and motorcycles are unrepresented.
- **Annotation noise.** The ground truth was annotated by one person from frame
  strips rendered by `scripts/make_line_strip.py`. Repeat reads of the same clip
  varied by up to two crossings on the denser clip, so the error figures carry
  roughly +/-2 crossings of annotation noise on top of the pipeline's own error.

## Layout

- `src/main.py` - command line entry point.
- `src/vehicle_counter/` - detector, tracker, counter, classifier, pipeline.
- `scripts/` - dataset fetch, crop extraction, contact sheets, annotation
  strips, training, evaluation.
- `data/annotations/` - counting ground truth, crop labels, train/test split.
- `models/vehicle_classifier.npz` - trained classifier weights.
- `docs/results/` - measured metrics and annotated output frames.
- `docs/methodology.md` - experiment log, annotation protocol, decisions.
- `tests/` - pytest suite on synthetic frames.

# 16. Cairo Junction Vehicle Counter and Classifier

Detect moving vehicles in fixed-camera traffic footage, track them, count how
many cross a virtual line and, when a trained classifier is supplied, label each
counted vehicle as a car, a bus/truck or a motorcycle.

Everything in this project is classical computer vision plus a small NumPy
model. The counting benchmark is built from **BMD-45**, a real CCTV vehicle
dataset with per-vehicle box annotations (see [Data](#data)).

## Results

All numbers below were produced by the scripts in this repository on the data
described in the next section. Nothing is estimated.

### Counting accuracy

The counting benchmark is eight 45-frame clips reconstructed from BMD-45
(`scripts/build_clips.py`, see [Data](#data)): 75 annotated line crossings in
total. A counted event is matched to an annotation when the two frames are
within 5 frames (0.5 s at 10 fps); an unmatched counted event is a false
positive, an annotation with no counted event is a miss.

The parameter choice was made on the tuning split (clips 00-03) and is reported
on the held-out split (clips 04-07) as well, so the improvement is visible on
clips the parameters were not chosen on.

| configuration | split | annotated | TP | FP | missed | precision | recall | F1 |
| ------------- | ----- | --------- | -- | -- | ------ | --------- | ------ | -- |
| previous release (min_area 60, no projection) | tuning (00-03) | 37 | 30 | 1 | 7 | 0.968 | 0.811 | 0.882 |
| previous release | held-out (04-07) | 38 | 30 | 2 | 8 | 0.938 | 0.789 | 0.857 |
| previous release | all clips | 75 | 60 | 3 | 15 | 0.952 | 0.800 | 0.870 |
| **this release** (min_area 45, crossings projected 12 frames) | tuning (00-03) | 37 | 32 | 2 | 5 | 0.941 | 0.865 | 0.901 |
| **this release** | held-out (04-07) | 38 | 31 | 3 | 7 | 0.912 | 0.816 | 0.861 |
| **this release** | all clips | 75 | 63 | 5 | 12 | 0.926 | **0.840** | 0.881 |

Recall on the same clips rises from **0.800 to 0.840**, and on the held-out
clips from 0.789 to 0.816, at the cost of two extra false positives across all
eight clips. Full per-clip output, including the frames of every false positive
and every miss, is in `docs/results/counting_metrics.json` and
`docs/results/counting_metrics.md`; reproduce with:

```bash
# the clips are not in the repository; fetch them first or this exits with that instruction
python scripts/fetch_bmd45.py --frames 48
python scripts/evaluate_counting.py
```

### What the previous release measured, and why that number is gone

The previous release evaluated counting on the UCSD traffic clips and reported
precision 0.815, recall 0.386 (27 of 57 crossings). That dataset has been
removed from this project: its official page carries no licence statement, and
the footage is pedestrians on campus walkways rather than road vehicles, so
neither the licensing position nor the domain matched what this project claims
to do. Those numbers are kept here only as the baseline this release improves
on, and they are **not comparable** to the table above: different clips,
different vehicle sizes, different annotation protocol.

The reason the BMD-45 recall is higher is the benchmark, not only the code. The
reconstructed clips paste real vehicles onto real road surfaces, so there are no
real occlusions, no real shadows moving with the vehicles and no real
compression noise on them; a detection that would break up in live footage often
survives here. The honest reading is that the clips measure the detector,
tracker and counter on real vehicle appearance, not the recall a camera operator
would see on a real junction.

### The weak recall, and what was done about it

Recall was the weak point in the previous release, and it is the part that was
worked on. Two measured causes were addressed:

1. **Tracks that stop short of the line.** A vehicle whose track ends a few
   frames before the line - because the clip ends, or because detection broke up
   and the tracker retired the identity - used to be dropped silently. The
   counter now projects the track's constant-velocity path forward and records
   the crossing when it falls within 12 frames (`extrapolate_frames`). This is
   what lifts the late crossings in clips 00, 02 and 05.
2. **Small far-lane vehicles.** The minimum blob area was 60 px, which discarded
   the smallest far-lane boxes after morphology. It is now 45 px, measured on the
   tuning split, and costs about two false positives across eight clips.

What is still missed, by inspection of the recorded misses: two vehicles that
overlap so closely that background subtraction produces a single blob (one
crossing counted, one lost), and vehicles in the far lane under 20 px wide that
never form a track at all. Both are recorded in `docs/results/counting_metrics.json`
rather than papered over.

### Vehicle classification

Not evaluated in this release. The weights the previous release shipped were
trained on crops from the removed UCSD clips, so they were removed with that
dataset rather than left in the repository backing a section that no longer has
a dataset behind it. The classifier itself (`src/vehicle_counter/classifier.py`)
is unchanged and the pipeline runs with `classifier=None`, reporting every
counted vehicle as `unclassified`. BMD-45 carries 14 fine vehicle classes, so
retraining it on real crops is a well-defined next step, not a rewrite.

## Data

## Overview

Counts and classifies vehicles crossing a line in a junction camera, so a road can be measured
over time from a fixed viewpoint.

## Problem statement

A junction camera sees occlusion, shadows and scale changes as vehicles approach. Counting is
only useful if the same vehicle is not counted twice, so tracking and crossing geometry matter as
much as detection.

## Objectives

- Detect and track vehicles through the junction.
- Count crossings of a projected line without double counting.
- Classify vehicles into the categories the dataset provides.
- Measure precision and recall on annotated crossings, not on frames.

## Algorithms

Background subtraction for foreground masks, connected-component association into tracks, a
projected crossing line for counting, and a classifier over track crops. Ground truth is
reconstructed from per-frame annotations into clip-level crossings.

## System architecture

`src/` holds detection, tracking, counting and classification. `scripts/` fetches BMD-45,
rebuilds clips from frames and annotations, and runs the counting evaluation.

### BMD-45 (Bengaluru Mobility Dataset)

- **Source:** https://huggingface.co/datasets/weizhiweide1/BMD-45
- **Licence:** CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- **Attribution:** BMD-45 (Bengaluru Mobility Dataset) by Akash Sharma, Chinmay
  Mhatre, Sankalp Gawali, Ruthvik Bokkasam, Brij Kishore, Vishwajeet Pattanaik,
  Tarun Rambha, Abdul R. Pinjari, Vijay Kovvali, Anirban Chakraborty, Punit
  Rathore, Raghu Krishnapuram and Yogesh Simmhan, CVPR Findings 2026, licensed
  CC BY 4.0.
- **Citation:** see `scripts/bmd45.py` (`CITATION`) and `data/annotations/bmd45_clips.json`.

BMD-45 is 45,986 frames at 1920x1080 from 3,679 operational CCTV cameras in
Bengaluru, with about 482,000 bounding boxes over 14 vehicle classes. Only a
bounded subset is used here: `scripts/fetch_bmd45.py` downloads the validation
annotations and 48 frames chosen on an even stride (455 boxes), and writes
`docs/results/dataset_summary.json`. **The dataset archive is not committed**;
`data/input/` is ignored.

![BMD-45 annotated frame](docs/results/bmd45/bmd45_annotated_frame.png)

BMD-45 is operational CCTV, so the published frame keeps the box geometry and the
class groups but not the photographic detail: the image is pixelated before the
boxes are drawn, so no pedestrian or number plate is readable. `scripts/make_figures.py`
renders it the same way.

The 14 classes collapse onto the pipeline's three groups as follows: Hatchback,
Sedan, SUV, MUV, Van and LCV become `car`; Bus, Truck, Mini-bus and
Tempo-traveller become `bus_truck`; Two-wheeler, Three-wheeler and Bicycle become
`motorcycle`. In the 48-frame subset that is 128 car boxes, 33 bus/truck boxes
and 294 two/three-wheeler and bicycle boxes - two-wheelers dominate, as they do
in real Bengaluru traffic.

### The reconstructed counting clips

BMD-45 is a **detection** dataset: every image is a single still sampled from a
long recording, so the dataset contains no temporal sequences and a counter
cannot be run on it as it stands. `scripts/build_clips.py` therefore rebuilds
short clips from it:

- **backgrounds are real frames.** An annotated frame is scaled to 640x360 and
  its vehicles are inpainted out, leaving that camera's road, markings, poles and
  lighting.
- **vehicles are real crops.** Each moving vehicle is cut from another annotated
  frame (box inset 12%, feathered edges) and keeps its own appearance, class and
  aspect ratio.
- **motion is synthetic.** Each vehicle follows a straight path at constant speed
  towards the line, with a small per-frame jitter, because the dataset does not
  record where any vehicle went next.

Ground truth is exact by construction: every vehicle has a known class, size,
lane, entry frame and crossing frame. `data/annotations/bmd45_clips.json` holds
all 75 crossings and the construction record; the clips themselves are ignored
by git (`*.avi`) and rebuilt by the script.

![Reconstructed clip frame](docs/results/bmd45/clip_crossing.png)

Read the counts with that construction in mind: the benchmark measures the
detector, tracker and counter on real vehicle appearance and a real road
surface, with synthetic motion and no real occlusion dynamics.

## Method

1. **Detection** (`src/vehicle_counter/detector.py`). MOG2 background
   subtraction with shadow detection off, a 3x3 open and a 5x5 close, then
   contour filtering by area (45 to 20000 px), width, height, aspect ratio and
   fill ratio. Shadows are off because the vehicles are dark and shadow pixels
   otherwise swallow the boxes; dilation is off because it merges neighbouring
   vehicles into one blob, which is worse than a fragmented detection.
2. **Tracking** (`src/vehicle_counter/tracker.py`). Hungarian assignment on a
   cost that mixes normalised centre distance (weight 0.85) with 1 - IoU, gated
   at 0.7. Tracks carry identity, age, hits and a constant-velocity model, coast
   for up to 20 frames without a detection, and are retired when they leave the
   image.
3. **Counting** (`src/vehicle_counter/counter.py`). Each track owns its side of
   the line. A crossing is recorded when the centroid leaves a dead band of 15%
   of the box height (minimum 3 px) on the far side, at most once per track, and
   only in the configured direction. A track first seen already past the line
   never counts, which stops a lost-and-reacquired vehicle from counting twice.
   A track that stops short of the line is projected forward on its
   constant-velocity path: if the projected crossing falls within
   `extrapolate_frames` (12) and the track is closing on the line faster than
   `extrapolate_min_speed` (1.5 px per frame) after at least three hits, one
   crossing is recorded and flagged `extrapolated` in the output.
4. **Classification** (`src/vehicle_counter/classifier.py`). Present but not
   evaluated in this release; see [Vehicle classification](#vehicle-classification).

## Commands

Setup:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Get the data (bounded subset, not committed):

```bash
python scripts/fetch_bmd45.py --frames 48          # frames + annotations + summary
python scripts/build_clips.py                      # reconstructed clips + ground truth
```

Count one clip and save annotated stills:

```bash
python src/main.py data/input/bmd45/clips/clip_00.avi \
    --direction up --line 0.60 \
    --json docs/results/clip_00.json \
    --stills 12,24,36 --stills-dir docs/results/clip_00 --crossing-stills 2
```

Measure counting accuracy against the annotations, and rebuild the figures:

```bash
python scripts/evaluate_counting.py
python scripts/make_figures.py
```

Run the tests:

```bash
python -m pytest tests -q
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. fetch frames and annotations (about 15 s, CC BY 4.0)
python scripts/fetch_bmd45.py --frames 48

# 2. rebuild clips and their crossing ground truth
python scripts/build_clips.py

# 3. count and classify, writing docs/results/counting_metrics.md
python scripts/evaluate_counting.py

# single image or clip through the CLI
python src/main.py path/to/frame.jpg -o data/output/annotated.jpg
```

The fetch step prints the licence note and refuses to run without the annotations it needs.

## Tests

The suite runs on synthetic frames: it needs neither the dataset nor a network
connection. It covers track association across frames, identity survival across a
detection gap, retirement of lost and off-screen tracks, exactly-once crossing,
jitter inside the dead band, direction filtering, tracks first seen past the
line, fragment stitching and its guards, projected crossings and their speed and
hit guards, end-of-stream finalisation, contour filtering by area/aspect/size,
invalid and empty frames, unreadable input, missing files, stills, and the CLI
including its exit codes.

## Output examples

`docs/results/bmd45/` holds two derived figures: a real BMD-45 frame with the
dataset's own annotations, and one frame of a reconstructed clip with the
pipeline's live tracks, counting line and running count.

## Limitations

- The vehicle-classification numbers in `docs/methodology.md` come from a labelling and training
  workflow that is not committed: 113 training crops from 19 clips and 40 test crops from 10
  clips were labelled and fitted in the working copy that produced them. The counting pipeline
  that is committed does not depend on those scripts, but the classification result is documented
  rather than reproducible.


- **The benchmark's motion is synthetic.** Straight paths, constant speed, no
  real occlusion dynamics, no real shadows moving with the vehicles. Numbers
  here measure detection and counting on real appearance, not real junction
  recall.
- **Merged blobs.** Two vehicles that overlap closely become one foreground
  blob: one crossing is counted and the other is lost. This is the largest
  remaining source of misses.
- **Very small vehicles.** Far-lane vehicles under about 20 px wide often never
  form a track.
- **Occlusion and shadows.** A vehicle hidden behind another loses its track.
  Shadows are deliberately ignored, which costs contrast on overcast footage.
- **Daylight only.** Every frame in the subset was captured between 06:00 and
  18:00 IST; night footage, headlights and wet-road reflections are untested.
- **Camera motion.** The pipeline assumes a fixed camera. Any pan, tilt or
  vibration invalidates the background model.
- **Classification is not evaluated.** No weights are shipped in this release.
- **Annotation provenance.** BMD-45 boxes were pre-annotated by a model and
  corrected by crowd annotators with majority voting; the dataset card documents
  the process. Individual box errors are possible, and the clips inherit them
  through the crops they use.

## Layout

- `src/main.py` - command line entry point.
- `src/vehicle_counter/` - detector, tracker, counter, classifier, pipeline.
- `scripts/bmd45.py` - dataset constants, licence, attribution, subset selection.
- `scripts/fetch_bmd45.py` - downloads the bounded subset and the dataset summary.
- `scripts/build_clips.py` - reconstructs the counting clips and their ground truth.
- `scripts/evaluate_counting.py` - baseline vs improved counting measurement.
- `scripts/make_figures.py` - renders the two README figures.
- `data/annotations/bmd45_clips.json` - committed ground truth for the clips.
- `docs/results/` - measured metrics, the dataset summary and the figures.
- `docs/methodology.md` - experiment log, tuning protocol, decisions.
- `tests/` - pytest suite on synthetic frames.

## Future improvements

- 48 frames is a subset; more of BMD-45 would test whether the tracker survives longer occlusions.
- Night-time and rain are not represented in the evaluated subset.
- Re-identification across occlusion is the main source of missed crossings.

## References

- BMD-45, CC BY 4.0: https://huggingface.co/datasets/weizhiweide1/BMD-45
- Dataset sources: `docs/dataset_sources.md`
- Counting metrics: `docs/results/counting_metrics.md`

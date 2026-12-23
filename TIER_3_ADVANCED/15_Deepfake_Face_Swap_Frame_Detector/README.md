# 15. Deepfake / Face-Swap Frame Detector

Classifies 96x96 face crops as real or manipulated and aggregates frame
predictions into a video-level decision.

This is a complete, end-to-end pipeline: synthetic manipulation generation,
face-crop training set construction, a small convolutional classifier, frame
and video evaluation, Grad-CAM inspection, and a test suite. All numbers in the
Results section were produced by the commands below on the hardware listed
there. The central finding is that the detector separates manipulations from
its own generator well and transfers poorly to manipulations it never saw.

## Pipeline

```
video frame -> Haar face detection -> face crop -> resize to 64x64
            -> SmallFaceNet -> frame probability -> video aggregation
```

## Data

## Overview

Detects face-swap manipulated frames with a classifier trained on manipulations generated
locally from face chips, and tested on manipulation families it never saw.

## Problem statement

A detector that memorises one manipulation family looks excellent on a random split and fails
on the next family. The project therefore separates the families it trains on from the ones it
tests on, and it refuses to use datasets whose terms do not allow it.

## Objectives

- Generate manipulations locally from a face dataset.
- Train a frame classifier on one family and test on unseen families.
- Report the drop across families rather than a single accuracy.
- Respect the source dataset's licence even when that blocks the run.

## Algorithms

Local face-swap generation from aligned face chips, a CNN frame classifier, and a
family-held-out evaluation protocol. Training augmentation is measured rather than assumed.

## System architecture

`src/` holds dataset building, the model, training and evaluation. `docs/dataset_card.md`
records the licence position of the face source and the exact wording it relies on.

FaceForensics++ and Celeb-DF require a signed request and manual approval, so
neither is used. Unlicensed re-uploads of them are not used either. The
manipulation set in this repository is generated locally from UTKFace face
chips. UTKFace carries no open licence: its own repository states, under
"License Claim", that the dataset is available for non-commercial research
purposes only, that the images were collected from the Internet and are not the
property of AICIP, and that copyright belongs to the original owners. That
permission does not cover redistribution or commercial use, so face images are
never committed here. See `docs/dataset_card.md` for the exact wording, the
source and the split policy.

Three manipulation families are generated:

| Family | How it is made | Used for |
|---|---|---|
| `swap_alpha` | Affine-warped source face, CIELAB colour match to the target, feathered elliptical alpha composite | Training and in-domain test |
| `swap_seamless` | Stronger warp, then Poisson (seamless-clone) blending, no alpha feathering | Held out; cross-generator transfer |
| `recompress` | Face region alone resampled and JPEG-recompressed at a different quality from the rest of the frame | Held out; cross-tampering transfer |
| `control` | Both classes are unmanipulated frames; label 1 is a second real frame | Spurious-signal control |

Manipulation strength is drawn per sample from {0.35, 0.55, 0.75, 0.95}. Every
frame in every family goes through the same finalisation: soft out-of-focus
border extension, random 256x256 crop, photometric jitter, and one JPEG pass
drawn from a shared quality range. Real and manipulated samples therefore
differ only by the manipulation itself, not by compression history.

## Model

`SmallFaceNet`: four convolutional blocks (16, 32, 64, 128 channels), each with
two 3x3 convolutions, batch normalisation and 2x2 max pooling, then global
average pooling and one linear layer. 294,258 parameters, 64x64 RGB input.
Deliberately small: it is trained on a single CPU core inside a fixed time
budget, and a compact model makes the transfer result easier to interpret than
a large pretrained backbone would.

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

OpenCV is pinned below 5.0 because the Haar cascade API used for face
detection is not present in the 5.x wheels.

## Reproducing

Point `--source-dir` at a local copy of the UTKFace 200x200 chips.

```bash
# 1. Generate stills and evaluation videos (~3 min)
python -m src.build_dataset --source-dir /path/to/UTKFace --out data/generated \
    --seed 2024 --n-bases 900 --frames-per-base 5

# 2. Train (~5 min on one core)
python -m src.train --data data/generated --out models/face_classifier.pt \
    --epochs 6 --input-size 64 --seed 7

# 3. Evaluate and write docs/results (~80 s)
python -m src.evaluate --data data/generated \
    --checkpoint models/face_classifier.pt --out docs/results --video-stride 2

# 4. Tests (< 5 s)
python -m pytest tests -q
```

Inference on a single video:

```bash
python -m src.main predict path/to/video.mp4 --checkpoint models/face_classifier.pt
```

## Training augmentation experiment

The training command accepts `--robust-augment` to apply random down/up-sampling,
mild blur, quantisation and low-level sensor noise to face crops. These
degradations are intended to reduce dependence on one exact rendering pipeline.
The option is off by default and is not a claimed metric improvement; re-run the
held-out cross-generator, cross-tampering and control evaluations before
updating the published results.

## Results

Hardware: one vCPU (Intel Xeon Platinum 8375C @ 2.90 GHz), 1.9 GB RAM, no GPU.
PyTorch 2.14.1+cpu, single thread. Training: 6 epochs, 6,120 training crops,
1,440 validation crops, batch 32, AdamW at 2e-3, cosine schedule, seed 7,
290.8 s total. Best validation AUC 0.9145.

### Frame level

Test split: 1,440 crops per set, 720 real and 720 manipulated, base identities
disjoint from training. Decision threshold 0.5.

| Test set | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| In-domain (`swap_alpha`) | 0.808 | 0.776 | 0.865 | 0.818 | 0.898 |
| Cross-generator (`swap_seamless`) | 0.676 | 0.707 | 0.603 | 0.651 | 0.756 |
| Cross-tampering (`recompress`) | 0.507 | 0.514 | 0.264 | 0.349 | 0.518 |
| Control (all unmanipulated) | 0.497 | 0.494 | 0.244 | 0.327 | 0.497 |

The control set contains no manipulated samples at all: both classes are
untouched frames and label 1 is a second real frame from the same identity. Its
AUC of 0.497 shows the detector is not separating real images from each other,
so the in-domain result is not driven by an artefact shared across classes.

Confusion matrix, in-domain frames (rows actual, columns predicted; real then
manipulated): `[[540, 180], [97, 623]]`.

### Video level

144 evaluation videos (48 per family), 16 frames each, 8 sampled frames per video, 24 base
identities per family, mean-probability aggregation at threshold 0.5. Video
level accuracy counts videos whose aggregated decision is correct.

| Test set | Videos scored | Accuracy | Precision | Recall | AUC | Majority-vote accuracy |
|---|---|---|---|---|---|---|
| In-domain (`swap_alpha`) | 47 / 48 | 0.830 | 0.786 | 0.917 | 0.888 | 0.787 |
| Cross-generator (`swap_seamless`) | 47 / 48 | 0.723 | 0.739 | 0.708 | 0.761 | 0.702 |
| Cross-tampering (`recompress`) | 46 / 48 | 0.500 | 0.500 | 0.261 | 0.516 | 0.500 |

Videos with no detected face in any sampled frame are reported as `no_faces`
rather than being scored; that is the difference between the 48 videos written
and the counts above. Mean per-frame agreement with the video decision is 0.921
in-domain. Two in-domain videos ended in an exact majority-vote tie and are
reported as inconclusive rather than being broken in favour of "manipulated".

### Transfer

Aggregation raises in-domain accuracy over the frame level (0.830 versus
0.808) because averaging suppresses individual frame errors. Transfer is where
the model fails. Accuracy falls from 0.808 to 0.676 when the manipulation is
made by a different compositing algorithm, and to 0.507, indistinguishable from
chance, when the tampering is a different type altogether. The AUC of 0.518 on
`recompress` is the honest summary: the detector has no general notion of
tampering, it has learned the blending artefacts of its own generator.

### Per-strength recall, in-domain

| Strength | Samples | Recall |
|---|---|---|
| 0.35 | 176 | 0.864 |
| 0.55 | 214 | 0.897 |
| 0.75 | 177 | 0.847 |
| 0.95 | 153 | 0.843 |

Recall is flat across strength, which suggests the detector is keyed to the
presence of the composite boundary rather than to how visible the blend is.

### Figures

- `docs/results/confusion_matrix_frames.png`, `confusion_matrix_videos.png`
- `docs/results/roc_curves.png` (all four test sets on one axis)
- `docs/results/training_curve.png`
- `docs/results/manipulation_examples.png` (real versus manipulated crops per family)
- `docs/results/example_detections.png` (video frames with the detected box and the crop used)
- `docs/results/gradcam_examples.png` (Grad-CAM on the last convolutional block)

## Limitations

Read this before using any number above.

- **The detector was trained on manipulations it generated itself.** It has
  never seen a real deepfake from FaceForensics++ or Celeb-DF. No claim is made
  that it detects deepfakes in general, and no such claim should be inferred
  from the in-domain figures.
- **Cross-generator transfer is the weak point.** A different compositing
  algorithm drops frame-level AUC from 0.898 to 0.756, and a different class of
  tampering drops it to chance. The learned features are generator-specific.
- **Face detection is a frontal Haar cascade.** Profile faces, occlusion, small
  faces and heavy compression cause missed detections; a missed detection
  becomes `no_faces`, not a verdict.
- **The identity pool is small and demographically narrow.** 900 identities
  from UTKFace, split by identity, are not a substitute for a benchmark.
- **Grad-CAM here is a qualitative check, not evidence of reasoning.** The maps
  show where the last convolutional block responds; they do not show that the
  model understands faces.
- **This tool must not be used to accuse anyone of anything.** A frame-level
  probability is not evidence that a person, video or image is fabricated. Any
  real decision about authenticity needs provenance checks and a validated
  detector, neither of which this repository provides.

## Layout

```
src/face_detect.py      Haar detection, crop extraction, video frame iteration
src/manipulations.py    swap_alpha, swap_seamless, recompress, frame finalisation
src/build_dataset.py    dataset and evaluation-video generation
src/model.py            SmallFaceNet, checkpoint save/load
src/train.py            CPU training loop with a wall-clock budget
src/evaluate.py         metrics and figures
src/predict.py          crop, frame and video inference
src/aggregate.py        mean and majority video aggregation
src/gradcam.py          Grad-CAM
src/main.py             CLI: crops, predict
tests/                  pytest suite, no downloaded video required
docs/dataset_card.md    source dataset, terms and split policy
docs/methodology.md     method, experiment log
docs/results/           metrics.json and figures
```

## Responsible use

Face imagery is not redistributed with this repository. Base faces come from
UTKFace, whose authors permit non-commercial research use only and state that
copyright in the images belongs to their original owners (see
`docs/dataset_card.md` for the exact wording), so no face image is committed
here: the example detection strips, the manipulation
comparison and the Grad-CAM grid are generated locally by the evaluation
script and left out of the repository on purpose. The committed figures are
the confusion matrices, the ROC curves and the training curve, which contain
no faces. Generated frames and crops are not committed either;
`data/generated/` and `models/` are ignored. Do not use this project on
images of people without their consent.

## Future improvements

- The build step needs UTKFace chips. They are research-only with no open licence, and the
  mirror is public, so the pipeline does run end to end on a machine that downloads them; what
  it may not do is redistribute them. The fetch is one unauthenticated request, recorded in
  `docs/dataset_sources.md`, and nothing it produces is committed. See `docs/claim_audit.md`
  for the reduced-set reproduction.
- Frequency-domain and compression-artefact detectors would generalise differently and are not
  implemented.
- Video-level aggregation is out of scope for a frame classifier.

## References

- UTKFace licence position: `docs/dataset_card.md`
- Dataset sources and the substitution refusal: `docs/dataset_sources.md`
- Results and the augmentation experiment: the Results section above

# Methodology — Deepfake / Face-Swap Frame Detector

## Problem framing

Binary classification of a face crop: `real` or `manipulated`. The video-level
decision is an aggregate of frame decisions, not a separate model.

## Data construction

1. Sample 900 base identities from UTKFace 200x200 chips with a fixed seed.
2. Split identities 68 / 16 / 16 into train, validation and test.
3. Detect the face once per identity in a padded version of the chip and cache
   the box, so every frame of one identity uses the same face geometry.
4. For each frame index, build one unmanipulated frame and one manipulated
   frame per family from the same base, then finalise both identically.
5. Crop the face box with a 5 percent margin, resize to 96x96, store as uint8.

Manipulation families and their parameters are documented in
`src/manipulations.py`; the strength schedule is {0.35, 0.55, 0.75, 0.95}.

## Model and training

`SmallFaceNet` (294,258 parameters), 64x64 RGB input, cross-entropy, AdamW
(learning rate 2e-3, weight decay 1e-4), cosine schedule, batch 32, six epochs,
augmentation limited to horizontal flip and a brightness gain of 0.9 to 1.1.
Training is single-threaded CPU and bounded by a wall-clock budget so a run
finishes in a predictable time. The best epoch by validation AUC is kept.

Batch size, learning rate and input resolution were chosen to fit a one-core
time budget of a few minutes, not by a search. No hyper-parameter search was
run, and no result here should be read as the best achievable with this model.

## Evaluation protocol

- Frame level: all four test sets, 1,440 crops each, threshold 0.5.
- Video level: 96 videos of 16 frames, 8 frames sampled per video, mean
  probability aggregation, plus majority vote as a secondary aggregator.
- Exact majority-vote ties are reported as inconclusive and excluded from the
  accuracy numerator rather than resolved toward "manipulated".
- Videos with no detected face are reported as `no_faces` and are not scored.
- Per-strength recall is reported for the in-domain family.

## What the numbers mean

The in-domain result measures the detector against its own generator. The two
held-out families measure whether anything generalises. They do not: a
different compositing algorithm costs about 0.14 AUC, and a different class of
tampering returns the model to chance. The control family confirms the
in-domain result is not an artefact of the shared pipeline.

## Experiment log

| Run | Data | Parameters | Result | Notes |
|---|---|---|---|---|
| 1 | 900 identities, seed 2024 | 96x96 input, 6 epochs, interrupted | val AUC 0.653 after epoch 1 | Abandoned: input resolution too slow for the time budget |
| 2 | same | 64x64 input, 6 epochs, seed 7 | val AUC 0.9145 | Reported run; checkpoint in `models/face_classifier.pt` |
| 3 | same | evaluation only | frame AUC 0.898 in-domain, 0.756 cross-generator, 0.518 cross-tampering, 0.497 control | See `docs/results/metrics.json` |

## Failure cases

- Manipulations by a different compositing algorithm are detected at 0.756
  AUC, and region-recompression tampering at 0.518: effectively no signal.
- Two in-domain videos produced an exact majority-vote tie.
- One in-domain and one cross-generator video had no detected face in any
  sampled frame, and two cross-tampering videos likewise.

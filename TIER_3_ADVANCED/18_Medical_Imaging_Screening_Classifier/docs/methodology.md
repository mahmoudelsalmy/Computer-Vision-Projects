# Methodology — Medical Imaging Screening Classifier

1. Define the input format and acquisition conditions.
2. Keep preprocessing separate from the core algorithm.
3. Save intermediate visualizations for debugging.
4. Record dataset source, license, train/validation/test split and random seed.
5. Evaluate on held-out examples and report failure cases, not only successful demos.

## Input format and acquisition

Chest radiographs from the public Chest X-Ray Images (Pneumonia) corpus (Kermany
et al., Cell 2018; the Mendeley release states the images are for research use
only), fetched with `src/fetch_data.py` from the Kaggle HTTP API without
credentials. Images are single-channel JPEGs of variable size
(median 1282x888 px, 5573 grayscale and 283 RGB), plus 4 macOS `.DS_Store` files
that are ignored. The 283 RGB files are converted to RGB on load after
grayscale-to-RGB expansion; no colour information is used.

## Preprocessing

Separated from the model and from the split:

- evaluation: convert to RGB, resize to 160x160, ImageNet mean/std normalisation;
- training: the same, preceded by a random affine transform (7 degrees, 5%
  translation, 0.95 to 1.05 scale). No horizontal flip, because laterality is
  anatomical information rather than nuisance variation.

Resizing is square and does not preserve aspect ratio. That is a deliberate
simplification and is listed as a limitation in the README.

## Splitting

The shipped folders are not used as a benchmark. All 5856 images are pooled, the
patient/study index encoded in each file name is used as a grouping key
(`person<N>`, `IM-<N>`, `NORMAL2-IM-<N>`), and whole groups are assigned to
train/validation/test at 70/15/15 with seed 42, stratified by class within each
split. Result: 4102 / 879 / 875 images over 1932 / 412 / 446 groups, no group in
two splits. `src/audit_duplicates.py` then checks the finished split for exact and
near duplicates that group isolation would not catch.

## Evaluation protocol

1. Train on the training split only, with validation AUC and metrics computed at
   threshold 0.5 after each epoch for monitoring. No test data is read.
2. Choose the decision threshold on the validation split by maximising Youden's J.
3. Apply that threshold, unchanged, to the test split once.
4. Report accuracy, sensitivity, specificity, precision, F1, ROC AUC, the
   confusion matrix, expected calibration error over 15 equal-width bins, the
   Brier score, a reliability diagram, an ROC curve, and a grid of example
   predictions with false negatives first.
5. Report a second, high-sensitivity operating point (validation threshold that
   reaches at least 0.90 sensitivity) because the cost asymmetry of screening
   means a single threshold is not a complete answer.

Undefined quantities are reported as `None`, never as zero. If the test split ever
contained a single class, specificity and AUC would be reported as undefined
rather than fabricated.

## Experiment log

| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| 1 | chest-xray-pneumonia (Kaggle mirror; research use only), 5856 images, grouped split seed 42 | ResNet-18 ImageNet, 160 px, batch 16, AdamW lr 3e-4, wd 1e-4, class-weighted CE, 4 epochs, CPU 1 core | Test AUC 0.9978, accuracy 0.9783, sensitivity 0.9797, specificity 0.9746, F1 0.9851 at threshold 0.2652 (Youden on validation); ECE 0.0242; training 27.2 min | Shipped val (16 images) unused. 264 of 2790 patient groups span the shipped folders, which is why the split was rebuilt. High scores are consistent with this dataset's known shortcuts, not with clinical usefulness. |

## Failure cases

The example grid in `docs/results/prediction_examples.png` shows the 13 test false
negatives and 3 false positives. Missed cases are mostly low-contrast images with
subtle opacity and, in several cases, unusual framing or a burned-in text
annotation. False positives concentrate on normal images with prominent
bronchovascular markings.

## Reproducibility

Seed 42 controls the split, weight initialisation, augmentation and batch order.
Batch order for an epoch is a fixed permutation of `(seed, epoch)`, and the
checkpoint stores the step inside the epoch, so a training run interrupted by the
wall-clock budget resumes into exactly the order an uninterrupted run would have
used. `docs/results/metrics.json` records the environment, the split summary and
the full per-epoch history for the reported run.

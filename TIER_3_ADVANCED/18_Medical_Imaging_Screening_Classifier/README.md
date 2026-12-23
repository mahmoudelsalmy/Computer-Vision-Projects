# 18. Medical Imaging Screening Classifier

Research classifier for normal/abnormal chest radiographs, with patient-grouped
splitting and imbalance-aware evaluation.

**This is a research and education exercise, not a diagnostic device.** It is not
validated for clinical use, it was not evaluated on Egyptian or any external
patient data, and its performance on one small public dataset does not transfer
to another hospital, scanner or population. See [Limitations](#limitations)
before reading the numbers.

## Objective

Binary classification of chest radiographs as NORMAL or PNEUMONIA, built to answer
a question that most tutorials on this dataset skip: what does the model score on
images it has genuinely never seen, from patients it has never seen, at a decision
threshold chosen before the test set was touched?

## Dataset

## Overview

Screens chest radiographs for pneumonia with a calibrated classifier, and states plainly that it
is a demonstration rather than a diagnostic tool.

## Problem statement

Medical screening models fail quietly: a high AUC can hide poor calibration, and a random split
can leak the same patient into training and test. Both problems are addressed explicitly here.

## Objectives

- Classify NORMAL against PNEUMONIA on a patient-grouped split.
- Choose the decision threshold on validation only.
- Report calibration (expected calibration error and Brier score), not only AUC.
- State the limits of the data and refuse any clinical claim.

## Algorithms

ResNet18 transfer learning at 160 px with class weighting, a threshold chosen by Youden's J on
validation, and a calibration analysis with a reliability diagram and Brier score.

## System architecture

`src/` holds the fetch, the splits, the model, training and evaluation. `docs/results/` holds the
metrics, the confusion matrix, the ROC curve and the reliability diagram.

Chest X-Ray Images (Pneumonia), Kermany et al., *Cell* 2018/2020. The dataset's
own release is on Mendeley Data (doi:10.17632/rscbjbr9sj, version 3). The
Mendeley page states the terms plainly: "This repository of images is made
available for use in research only" (checked 21 December 2026 at
https://data.mendeley.com/datasets/rscbjbr9sj/3). It does not offer a Creative
Commons licence, and this README does not claim one. The DataCite metadata for
version 2 does carry a `cc-by-4.0` rights field, which contradicts the page's
research-only statement; where the two disagree, the stricter statement on the
page is the one this project follows. This project downloads the Kaggle mirror
`paultimothymooney/chest-xray-pneumonia`, whose listing records the licence as
"Other (specified in description)". The download endpoint is the public Kaggle
HTTP API and needs no account, API token or data-use agreement.

So the images are used here for research and education only, they are not
redistributed with this repository, and anyone reusing this code has to satisfy
the dataset's own terms themselves.

```bash
python src/fetch_data.py --dest data/input --inspect --report docs/results/dataset_report.json
```

The archive is 2.46 GB; the extracted image tree is 1.2 GB. It is never committed.

### What the dataset actually contains

Measured by `src/fetch_data.py --inspect` on the downloaded archive; the full
output is in `docs/results/dataset_report.json`.

| Property | Value |
|---|---|
| Images | 5856 |
| Shipped `train` | 5216 (1341 NORMAL, 3875 PNEUMONIA) |
| Shipped `val` | 16 (8 NORMAL, 8 PNEUMONIA) |
| Shipped `test` | 624 (234 NORMAL, 390 PNEUMONIA) |
| Colour modes | 5573 grayscale, 283 RGB |
| Image width | min 384, median 1282, max 2916 px |
| Image height | min 127, median 888, max 2713 px |
| Patient/study groups inferred from file names | 2790 |
| Groups with images in more than one shipped folder | 264 |
| Byte-identical duplicate groups | 30 (62 images), none spanning shipped folders |
| Non-image files | 4 `.DS_Store` files mixed into the class folders |

Patient identifiers: the release ships **no patient metadata**. File names do
encode an index, `person<N>_bacteria_<k>.jpeg` and `person<N>_virus_<k>.jpeg` for
pneumonia cases and `IM-<N>-<k>.jpeg` / `NORMAL2-IM-<N>-<k>.jpeg` for normal cases.
That index is the grouping key used here, namespaced per class. It is an inferred
identifier: two patients recorded under the same index would be merged, and one
patient recorded under two indices would be split.

### Known problems with the shipped split

1. The shipped validation set holds 16 images, 0.3% of the corpus. A threshold or
   hyper-parameter tuned on it is tuned on noise.
2. Patients leak across the shipped folders: 264 of the 2790 inferred groups have
   images in more than one of `train`, `val` and `test`, so the shipped test set
   shares patients with the shipped training set.
3. The classes are imbalanced at roughly 2.9:1 (4273 pneumonia to 1583 normal), so
   accuracy alone flatters a model that over-predicts pneumonia.

The shipped folders are therefore used only as a source of images. The evaluation
split is rebuilt from scratch (next section), and no result in this README is
reported on the shipped `val` or `test` folders.

## Split

`src/splits.py` pools every image from all three shipped folders, groups them by
the inferred patient index, and assigns whole groups to train/validation/test with
a fixed seed, stratifying by class within each split. A group can only land in one
split, so no patient index contributes images to two of them.

Settings: seed 42, ratios 0.70/0.15/0.15, saved to `data/output/splits.json` and
summarised in `docs/results/split_manifest.json`.

| Split | Images | Groups | NORMAL | PNEUMONIA |
|---|---|---|---|---|
| train | 4102 | 1932 | 1107 | 2995 |
| validation | 879 | 412 | 240 | 639 |
| test | 875 | 446 | 236 | 639 |

The split is reproducible: the same pool and seed give the same assignment on any
machine, and `tests/test_splits.py` asserts determinism, stratification, and that
no group appears in two splits.

### Cross-split duplicate audit

Group isolation is only as good as the inferred identifier, so `src/audit_duplicates.py`
checks the resulting split directly. Results in `docs/results/duplicate_audit.json`:

| Check | Result |
|---|---|
| Exact duplicates (MD5 over the file) | 30 groups, 62 images, **0** spanning splits |
| Average-hash pairs at Hamming distance 0 | 0 cross-split |
| at distance <= 4 of 256 bits | 1 cross-split |
| at distance <= 8 | 14 cross-split |
| at distance <= 12 | 201 cross-split |
| at distance <= 16 | 1633 cross-split |

A 16x16 average hash describes coarse brightness structure, which every chest
radiograph shares, so the larger counts are mostly false positives: the closest
cross-split pair (4 of 256 bits) was inspected by eye and is two different
patients. The useful reading is that exact duplication across splits is zero, and
that a hash cannot prove the absence of near-duplicate patients. Residual overlap
in the test numbers is therefore bounded but not excluded.

## Model and training

- ResNet-18 with ImageNet initialisation, two-output head (`src/model.py`).
- Input 160x160, grayscale converted to three channels, ImageNet normalisation.
- Augmentation: random affine only (rotation 7 degrees, translation 5%, scale
  0.95 to 1.05). No horizontal flip: a radiograph has laterality.
- Loss: class-weighted cross-entropy, weights `[1.46, 0.54]` from inverse class
  frequency in the training split.
- Optimiser: AdamW, base learning rate 3e-4, weight decay 1e-4, 20-step linear
  warm-up then cosine decay to 2% of the base rate.
- 4 epochs, batch size 16, seed 42.

Training is resumable: `src/train.py --max-seconds N` stops at a step boundary,
writes `checkpoint.pt`, and continues from the same batch when re-run.

### Hardware and time

Single CPU core, 2 GB RAM, no GPU, Python 3.10.12, torch 2.14.1+cpu.

| Stage | Wall clock |
|---|---|
| Dataset download and extraction | 35 s |
| Training, 4 epochs over 4102 images | 27.2 min |
| Inference on validation plus test (1754 images) | 57 s |
| Test suite (53 tests) | 4 s |

Training was split across several invocations with the same command; the total
training time above is the sum of the steps actually spent training.

### Validation during training

Validation split, 879 images, threshold 0.5.

| Epoch | Train loss | Accuracy | Sensitivity | Specificity | ROC AUC |
|---|---|---|---|---|---|
| 1 | 0.1122 | 0.9738 | 0.9906 | 0.9292 | 0.9916 |
| 2 | 0.0785 | 0.9636 | 0.9640 | 0.9625 | 0.9937 |
| 3 | 0.0576 | 0.9681 | 0.9703 | 0.9625 | 0.9954 |
| 4 | 0.0294 | 0.9704 | 0.9734 | 0.9625 | 0.9960 |

## Results

The decision threshold is chosen on the validation split only, by maximising
Youden's J (sensitivity + specificity - 1). It selects **0.265216**, with
validation sensitivity 0.9844 and specificity 0.9583. That threshold is then
applied unchanged to the test split.

### Held-out test set

875 images (236 NORMAL, 639 PNEUMONIA), prevalence 0.730.

| Threshold | Accuracy | Sensitivity | Specificity | Precision | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| 0.265 (chosen on validation) | 0.9783 | 0.9797 | 0.9746 | 0.9905 | 0.9851 | 0.9978 |
| 0.500 (default, for reference) | 0.9737 | 0.9687 | 0.9873 | 0.9952 | 0.9818 | 0.9978 |

### Reproduction run (23 December 2026)

The documented four-epoch training was run again from a clean virtual environment with a
different PyTorch build (2.14.1+cu130) on one CPU core, resumed across several foreground
bursts, twelve minutes of training in total. The same evaluation script scored the same
875-image test split, with the threshold chosen on validation only, as the project requires:

| Metric | Committed run | Reproduction |
|---|---|---|
| Chosen threshold | 0.265 | 0.628 |
| Accuracy | 0.9783 | 0.9771 |
| Sensitivity | 0.9797 | 0.9750 |
| Specificity | 0.9746 | 0.9831 |
| Precision | 0.9905 | 0.9936 |
| F1 | 0.9851 | 0.9842 |
| ROC AUC | 0.9978 | 0.9977 |
| Expected calibration error | in the table above | 0.0165 |
| Brier score | in the table above | 0.0162 |

The two runs agree to within 0.005 on every quality metric, while the validation split picked
a different threshold (0.628 against 0.265), which is the honest spread of that choice on this
validation size. Records: `docs/results/metrics_reproduction_torch2_14.json` and
`docs/results/training_history_reproduction_torch2_14.json`. The committed numbers above stay
as the primary result.
are left as the primary result.


Confusion matrix at the chosen threshold: 626 true positives, 6 false positives,
230 true negatives, 13 false negatives.

For a screening context where missing a positive case is the costly error, the
validation data also supports a high-sensitivity operating point: threshold
0.9447, which gives test sensitivity 0.9061, specificity 1.0000, precision 1.0000,
60 false negatives and 0 false positives. Reporting both is the point: the same
model trades 47 missed pneumonia cases for 6 avoided false alarms depending on
where the threshold sits, and that choice belongs to a clinical protocol, not to
the training script.

### Calibration

| Measure | Test | Validation |
|---|---|---|
| Expected calibration error, 15 equal-width bins | 0.0242 | 0.0154 |
| Brier score | 0.0206 | not reported |

The reliability diagram below shows the model is close to calibrated but not
uniformly so: predictions concentrate in two spikes, near 0.0 and near 1.0, with
very few images in the middle bins. Where it is uncertain it is somewhat
under-confident, and the small middle bins are too sparsely populated to support
any calibration claim there.

### Figures

![Confusion matrix on the test set](docs/results/confusion_matrix.png)

![Reliability diagram on the test set](docs/results/reliability_diagram.png)

![ROC curve on the test set](docs/results/roc_curve.png)

![Example test predictions, false negatives first](docs/results/prediction_examples.png)

The example grid is ordered by interest rather than by index: all 13 false
negatives first, then false positives. Several missed cases show only subtle
opacity, and several images carry laterality markers or text annotations burned
into the pixel data, which a network can exploit.

## Reproduction

From this directory, Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/fetch_data.py --dest data/input --inspect --report docs/results/dataset_report.json
python src/splits.py --data-root data/input/chest_xray --out data/output/splits.json --seed 42
python src/train.py --splits data/output/splits.json --out-dir data/output/run \
    --epochs 4 --image-size 160 --batch-size 16 --max-seconds 0
python src/evaluate.py --splits data/output/splits.json --model data/output/run/model.pt \
    --out-dir docs/results
python src/audit_duplicates.py --splits data/output/splits.json \
    --out docs/results/duplicate_audit.json
python -m pytest tests -q
```

On a slower machine, replace `--max-seconds 0` with a budget such as
`--max-seconds 600` and re-run the same command until it prints
`training complete`.

`python src/main.py {fetch,split,train,evaluate,all}` runs the same stages.

## Tests

53 tests (49 test functions, four parametrised), no dataset required (synthetic images and synthetic splits):

- split determinism for a fixed seed, sensitivity to the seed, no patient group in
  two splits, every image assigned exactly once, ratio and stratification bounds,
  single-class pools, invalid ratios, save/load round-trip;
- metric values against hand-computed numbers, including sensitivity and
  specificity, a hand-counted ROC AUC of 7/9, and ECE on two analytic cases;
- single-class input returning `None` for undefined quantities instead of a
  fabricated zero;
- threshold selection: Youden's J optimum, determinism, interior optimum when no
  threshold separates the classes, sensitivity targets;
- model save/load round-trip: identical outputs and every parameter equal;
- an unreadable image returning a marked zero tensor without raising, and a
  corrupt neighbour not affecting readable images.

## Limitations

Read this before quoting any number above.

1. **Not a medical device.** This model is not validated for clinical use, has no
   regulatory clearance, and must not be used for diagnosis, triage or screening
   decisions. It exists to demonstrate a measurement methodology.
2. **Single dataset, single institution.** All images come from one public corpus
   collected at a single centre from paediatric patients. Performance on adult
   radiographs, other scanners, other acquisition protocols, or Egyptian hospital
   data is unknown and should be assumed to be worse.
3. **No external validation.** Nothing here was evaluated on a second cohort. A
   held-out split of the same corpus is not external validation.
4. **Shortcut learning is likely.** This dataset is known to be easy, and its
   images contain laterality markers, text annotations and framing differences
   correlated with class. A model can score well by reading those cues rather than
   lung opacity. Nothing in this repository tests for that, and no occlusion or
   attribution analysis was run, so the reported AUC should be read as an upper
   bound on clinically meaningful signal.
5. **The patient grouping key is inferred from file names.** It reduces patient
   leakage relative to the shipped split but cannot eliminate it. The duplicate
   audit bounds the remaining near-duplication; it does not prove its absence.
6. **Small, imbalanced corpus.** 5856 images with 236 normal test images means the
   specificity estimate carries a 95% confidence interval of roughly plus or minus
   2 percentage points, and subgroup performance (age, sex, view, device) cannot
   be estimated at all. No subgroup analysis is reported because the dataset ships
   no such metadata.
7. **One model, one seed, no hyper-parameter search.** No repeated runs, no
   cross-validation, no confidence intervals on the difference between thresholds.
8. **Thresholds are dataset-specific.** The 0.265 threshold is calibrated to this
   prevalence and this calibration; it would not transfer to another setting
   unchanged.
9. **Preprocessing is a square resize.** Aspect ratio is not preserved, unlike
   most clinical pipelines, and no lung-field cropping or intensity standardisation
   is applied.

## Layout

```
18_Medical_Imaging_Screening_Classifier/
├── README.md
├── requirements.txt
├── data/
│   ├── input/            dataset (downloaded, not committed)
│   └── output/           splits, checkpoints, run artefacts (not committed)
├── docs/
│   ├── methodology.md
│   └── results/          metrics.json, dataset report, audit, figures
├── src/
│   ├── fetch_data.py     download, verify, measure the dataset
│   ├── splits.py         patient-grouped stratified split
│   ├── data.py           dataset, transforms, corrupt-image handling
│   ├── model.py          ResNet-18 construction and checkpoint I/O
│   ├── metrics.py        metrics, calibration, threshold selection
│   ├── train.py          resumable, wall-clock-budgeted training
│   ├── evaluate.py       held-out evaluation and figures
│   ├── audit_duplicates.py  cross-split duplicate audit
│   └── main.py           stage CLI
└── tests/                pytest suite, no dataset needed
```

## Reference

Kermany DS, Goldbaum M, Cai W, et al. Identifying Medical Diagnoses and Treatable
Diseases by Image-Based Deep Learning. *Cell*. 2018;172(5):1122-1131.

## Future improvements

- The dataset is paediatric and single-source; adult radiographs are out of distribution.
- Patient-level grouping depends on the identifiers the release provides, which are limited.
- Any deployment would need external validation and regulatory review, neither of which is
  claimed here.

## References

- Chest X-Ray Images (Pneumonia), Kermany et al.: https://data.mendeley.com/datasets/rscbjbr9sj/3
- Dataset sources and licence position: `docs/dataset_sources.md`
- Metrics and calibration: `docs/results/metrics.json`

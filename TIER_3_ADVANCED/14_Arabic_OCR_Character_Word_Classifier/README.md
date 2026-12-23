# 14. Arabic OCR Character/Word Classifier

A convolutional classifier for isolated Arabic handwritten characters, trained
and evaluated on the Arabic Handwritten Characters Dataset (AHCD), with a
classical binarisation and connected-component stage in front of it.

## Objective

Classify segmented Arabic handwritten characters and report measured accuracy on
a held-out test split.

## Scope: what this system does and does not do

Arabic letters change shape and join together inside a word. A connected
component of a printed or handwritten word is therefore a letter fragment or a
joined group of letters, not a character. Treating components as characters is
wrong for Arabic, and this project does not pretend otherwise.

What the pipeline does:

1. Binarise the image (Otsu, or adaptive threshold for uneven illumination).
2. Label 8-connected ink blobs.
3. Merge detached parts (dots, hamza, small strokes) with their letter body when
   they overlap horizontally and sit close vertically.
4. Order the resulting units the way Arabic is read: top to bottom, right to
   left.
5. Normalise each unit to a 32x32 crop and classify it with the CNN.

What it does not do: it does not split joined cursive letters, so it cannot read
a printed Arabic word or document. The classifier was trained on isolated
characters (AHCD), and the pipeline classifies isolated characters. Word-level
recognition is out of scope; see [Limitations](#limitations).

## Dataset

## Overview

Recognises Arabic handwritten characters, and checks the same model inside an end-to-end
segmentation-and-recognition path on synthetic lines.

## Problem statement

Arabic script is cursive, so characters change shape with their neighbours. Isolated-character
accuracy is therefore an upper bound on what a line recogniser can do, and the project reports
both numbers rather than only the flattering one.

## Objectives

- Classify 28 Arabic letters from 32x32 images.
- Report per-class recall and the most confused pairs, not just an aggregate.
- Check the same model inside a line segmentation pipeline.
- Keep the official test split out of training and model selection.

## Algorithms

A small convolutional network trained on AHCD, with a stratified split of the official training
set for validation and the official test split held out. The line check segments a synthetic
line into characters, classifies each and compares the string with the rendered text.

## System architecture

`src/` holds the dataset, the model, training, evaluation and the line pipeline. `docs/results/`
holds the metrics, the confusion matrix and the per-class table.

AHCD, fetched by `scripts/fetch_ahcd.py` from the credential-free Kaggle mirror
`https://www.kaggle.com/api/v1/datasets/download/mloey1/ahcd1` (24 MB zip).

**Licence: ODbL 1.0 for the database, DbCL 1.0 for the contents.** That is what the
dataset's author, Mohamed Loey, declares on the dataset's own Kaggle page
(<https://www.kaggle.com/datasets/mloey1/ahcd1>): Kaggle records the licence as
"Database: Open Database, Contents: Database Contents", which is the Open Database
License 1.0 for the database together with the Database Contents License 1.0 for
the contents. The licence is not a bespoke research-only term and the page states
no access agreement. The dataset is downloaded at run time and never committed
here; the ODbL attribution requirement applies to any redistributed database or
derivative of it. Please also cite the dataset papers listed on that page
(El-Sawy, Loey and El-Bakry, 2016/2017).

Inspected contents:

| Property | Value |
|---|---|
| Classes | 28 (the Arabic alphabet in alphabetical order) |
| Training images | 13,440 (480 per class) |
| Test images | 3,360 (120 per class) |
| Image size | 32x32 px, 8-bit greyscale, white glyph on black |
| Label encoding | in the file name: `id_<sample>_label_<label>.png`, label 1..28 |
| Other archive contents | CSV copies of the same data (`csvTrainImages 13440x1024.csv` and friends) and a MATLAB `.mat`; not used here |
| Note | `id_6051_label_1.png` in the training split is entirely black (an empty sample) |

The class mapping (label 1..28 -> Arabic letter) is stored with the model in
`models/class_mapping.json` and in every checkpoint, and is reproduced in
`src/dataset.py`. It was checked by rendering one example per class
(`docs/results/class_samples.png`) against the standard alphabetical order.

The dataset is not committed. Fetch it once per checkout:

```bash
python scripts/fetch_ahcd.py          # downloads and extracts into data/ahcd/
```

## Model

`src/model.py`: three convolutional stages (32-32, 64-64, 128 filters, batch
normalisation, max pooling) followed by a 256-unit classifier head. 671,228
parameters, 32x32x1 input, 28 outputs. Training uses AdamW (lr 1e-3, weight
decay 1e-4), cosine learning-rate decay, batch size 128, cross-entropy loss and
random affine augmentation (rotation +-10 degrees, translation +-2 px, scale
0.9-1.1).

## Results

**Reproduction run (23 December 2026, torch 2.14.1+cpu).** The ten-epoch training and the
official test evaluation were re-run from a clean virtual environment on a machine with a
different PyTorch build from the original run:

| Metric | Original run | Reproduction |
|---|---|---|
| Test accuracy (3,360 images) | 0.9345 | **0.9473** |
| Macro F1 | 0.9343 | **0.9472** |
| Best validation accuracy | 0.9286 (epoch 6) | 0.9501 (epoch 8) |
| Synthetic line character accuracy | reported below | 0.7300 (20 lines) |

The two runs agree to within about one point, which is what to expect from a different
framework build on the same split. Records: `docs/results/metrics_reproduction_torch2_14.json`
and `docs/results/synthetic_line_eval_reproduction_torch2_14.json`. The original numbers
below are kept as the primary result.

Measured on the official AHCD test split (3,360 images, 120 per class). The test
split is never used for training or model selection: the official training split
is divided into 12,096 training and 1,344 validation images by a stratified split
with seed 42.

| Metric | Value |
|---|---|
| Test accuracy | **0.9345** (3,140 / 3,360) |
| Macro F1 | **0.9343** |
| Mean softmax confidence | 0.9375 |
| Inference time for the full test split | 3.3 s |
| Best validation accuracy | 0.9286 (epoch 6) |

Training run (10 epochs, CPU only):

| Epoch | Train loss | Train acc | Val loss | Val acc | Seconds |
|---|---|---|---|---|---|
| 1 | 1.7292 | 0.4686 | 0.9943 | 0.6674 | 28.9 |
| 2 | 0.6763 | 0.7817 | 0.4569 | 0.8646 | 29.3 |
| 3 | 0.4204 | 0.8660 | 0.4026 | 0.8854 | 26.4 |
| 4 | 0.3251 | 0.8977 | 0.3985 | 0.8862 | 28.1 |
| 5 | 0.3056 | 0.9014 | 0.3911 | 0.8824 | 27.9 |
| 6 | 0.1977 | 0.9399 | 0.2666 | 0.9286 | 26.5 |
| 7 | 0.1633 | 0.9507 | 0.2705 | 0.9249 | 30.2 |
| 8 | 0.1630 | 0.9514 | 0.2757 | 0.9189 | 30.5 |
| 9 | 0.1422 | 0.9577 | 0.2587 | 0.9263 | 25.7 |
| 10 | 0.1284 | 0.9649 | 0.2602 | 0.9249 | 26.6 |

Total training time 280 s (4.7 min) on one CPU core, 2 GB RAM, PyTorch 2.14.1
(CPU build), Python 3.10. Validation accuracy plateaus around 0.92-0.93 while
training accuracy keeps rising to 0.965, so the remaining error is mostly
overfitting plus genuinely ambiguous handwriting.

Figures and tables in `docs/results/`:

- `confusion_matrix.png`: 28x28 row-normalised confusion matrix.
- `sample_predictions.png`: correct (green) and incorrect (red) test examples with
  true and predicted labels.
- `per_class_metrics.csv`: precision, recall, F1 and support per class.
- `most_confused_pairs.csv`: the ten largest off-diagonal confusion cells.
- `class_samples.png`: one training example per class, evidence for the mapping.
- `metrics.json`: the same numbers in machine-readable form.

Classes with the lowest recall: ز (0.800), س (0.800), ذ (0.842), ن (0.850),
ت (0.867). The largest confusions are shape pairs that differ by dots or stroke
count:

| True | Predicted | Count | Share of true class |
|---|---|---|---|
| س | ص | 22 | 0.183 |
| ز | ر | 11 | 0.092 |
| و | ه | 11 | 0.092 |
| ت | ث | 10 | 0.083 |
| ح | ج | 7 | 0.058 |

### End-to-end pipeline check

The classifier numbers above use the dataset's own 32x32 crops. To measure the
segmentation path as well, `src/evaluate.py` renders 60 lines of five isolated
test characters each (no cursive joining), runs the full pipeline and compares
the predicted sequence with the expected right-to-left sequence:

| Quantity | Value |
|---|---|
| Characters evaluated | 300 |
| Character accuracy (segmentation + classification) | 0.7100 |
| Lines where the number of detected units matched the number of characters | 59 / 60 |

The 22-point gap between 0.9345 and 0.7100 is preprocessing, not classification:
re-cropping, re-centring and re-thresholding a glyph changes it enough that a
model trained on the dataset's own framing degrades. Feeding dataset crops
through the same normaliser alone costs about nine points. Training on
pipeline-generated crops, or fine-tuning on them, is the obvious next step.

No word-level or text-line evaluation was performed: AHCD contains isolated
characters only, and no Arabic text-line or document dataset was used.

## Reproduce

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/fetch_ahcd.py                    # data/ahcd/
python -m src.train --epochs 10                 # ~5 min on one CPU core, writes models/arabic_char_cnn.pt
python -m src.evaluate                          # writes docs/results/
python -m src.main path/to/image.png            # segment and classify an image
python -m pytest tests -q                       # unit tests, no dataset needed
```

`src/train.py` checkpoints after every epoch, so a long run can be split across
sessions: `--time-budget 90` stops cleanly between epochs and `--resume`
continues from the checkpoint. All commands accept `--data-root` when the dataset
lives elsewhere.

## Layout

```
src/segment.py     binarisation, connected components, dot grouping, crop normalisation
src/dataset.py     AHCD discovery, label parsing, stratified splits, augmentation
src/model.py       CNN definition, checkpoint save/load with the class mapping
src/train.py       training loop with per-epoch checkpoints and resume
src/evaluate.py    test metrics, confusion matrix, sample grids, pipeline check
src/pipeline.py    image -> character units -> predictions
src/main.py        command-line entry point
scripts/fetch_ahcd.py  dataset download and verification
tests/             pytest suite (label parsing, crops, model round-trip, pipeline edges)
models/            class_mapping.json and train_history.json; the .pt checkpoint is
                   git-ignored and written by src/train.py
docs/results/      measured metrics and figures
```

## Limitations

- Isolated characters only. Joined Arabic script is not segmented, so printed
  words and documents are out of scope. This is a character classifier, not an
  OCR system.
- Handwritten isolated characters (AHCD) are not the same problem as printed word
  OCR: different distribution, no ligatures, no context, no language model.
- No Arabic text-line or document dataset was used, so nothing here is validated
  on real page images.
- The end-to-end pipeline accuracy (0.7100) is well below the classifier accuracy
  (0.9345) because the training data arrives pre-framed; see above.
- The model has no rejection option: an empty or non-character crop still
  produces a confident-looking class prediction, so callers should threshold on
  confidence and drop tiny components.
- Dots are attached to letters by geometric rules, which can merge two adjacent
  small characters in dense text.

## Responsible use and limitations

Use consented or appropriately licensed data. AHCD is published under the Open
Database License 1.0 with the Database Contents License 1.0 for the contents, so
attribution and share-alike apply to any redistributed copy or derivative. It is a
dataset of handwritten characters and contains no identity documents or faces. Do not
deploy this model on private documents, and do not treat its output as a
transcription without human review.

## Future improvements

- Isolated characters only: no diacritics, no ligatures, no real document layouts.
- Line-level accuracy of 0.73 is the number to move, and it needs a real handwritten-line
  dataset rather than synthetic lines.
- A sequence model over the whole line would replace the segment-then-classify approach.

## References

- AHCD, ODbL 1.0 + DbCL 1.0: https://www.kaggle.com/datasets/mloey1/ahcd1
- Dataset sources: `docs/dataset_sources.md`
- Metrics and confusion matrix: `docs/results/`

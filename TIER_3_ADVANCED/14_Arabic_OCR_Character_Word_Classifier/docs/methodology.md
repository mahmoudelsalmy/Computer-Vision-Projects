# Methodology — Arabic OCR Character/Word Classifier

1. Define the input format and acquisition conditions.
2. Keep preprocessing separate from the core algorithm.
3. Save intermediate visualizations for debugging.
4. Record dataset source, license, train/validation/test split and random seed.
5. Evaluate on held-out examples and report failure cases, not only successful demos.

## Applied to this project

**Input.** A single-channel image containing isolated Arabic characters: either a
32x32 AHCD sample or a photograph/scan of separate characters. Real words are out
of scope because Arabic letters join and a connected component is then a letter
group, not a character.

**Pipeline stages.**

| Stage | Module | Decision |
|---|---|---|
| Binarisation | `segment.binarize` | Otsu by default; polarity decided from the image border so both dark-on-light pages and light-on-dark glyph images work |
| Segmentation | `segment.connected_components` | 8-connectivity; blobs below 20 px (noise) and above 90% of the frame (borders) dropped; crops keep the grey levels of the source image rather than a hard mask |
| Dot grouping | `segment.group_components` | Two components merge when their horizontal spans overlap by at least 50% of the narrower box and the vertical gap is at most 45% of the taller box |
| Reading order | `segment.sort_reading_order` | Lines top to bottom, units right to left (Arabic direction) |
| Normalisation | `segment.normalize_crop` | Ink bounding box scaled so its longest side covers 50% of a 32x32 canvas and centred; no resize when the glyph is already within 15% of that scale, to avoid blurring |
| Classification | `model.ArabicCharCNN` | 671k-parameter CNN, 28 outputs |

The 50% ink fraction was chosen from the dataset: the median longest ink side of
an AHCD image is 0.53 of the frame.

**Data.** AHCD via `scripts/fetch_ahcd.py` (Kaggle mirror `mloey1/ahcd1`, no
credentials). 13,440 training images, 3,360 test images, 28 classes, 32x32,
labels in file names. The official test split is used only by `src/evaluate.py`.
The official training split is split into 12,096 training / 1,344 validation
images, stratified by class, seed 42.

**Training.** AdamW, lr 1e-3 with cosine decay, weight decay 1e-4, batch 128,
10 epochs, cross-entropy, affine augmentation (rotation +-10 degrees,
translation +-2 px, scale 0.9-1.1). One CPU core.

**Evaluation.** Accuracy, macro F1, per-class precision/recall/F1, row-normalised
confusion matrix and the ten largest off-diagonal cells, all on the held-out test
split. A separate end-to-end check renders lines of isolated test characters and
runs segmentation plus classification, because classifier accuracy alone hides
preprocessing losses.

## Experiment log

| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| 1 | AHCD, official split | CNN 671k params, 10 epochs, batch 128, lr 1e-3 cosine, seed 42 | test accuracy 0.9345, macro F1 0.9343 | 280 s training on one CPU core; best validation accuracy 0.9286 at epoch 6 |
| 2 | same checkpoint, end-to-end | 60 synthetic lines x 5 isolated characters | character accuracy 0.7100 | segmentation detects the right unit count on 59/60 lines; the gap to 0.9345 is preprocessing mismatch |

Diagnostic runs that informed the preprocessing choices (600 test images each):
classifier on raw dataset crops 0.935; through a binarising normaliser 0.797;
through a grey-level-preserving normaliser 0.848; pipeline end-to-end 0.710 on
rendered lines. Details in the README.

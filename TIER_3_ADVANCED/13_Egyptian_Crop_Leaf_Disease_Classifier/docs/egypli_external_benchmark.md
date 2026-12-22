# EgyPLI external benchmark intake

## Why this is a separate benchmark

EgyPLI is a real Egyptian field dataset collected in Abu-Mustafa Village,
Kafr El-Sheikh, Egypt, during July–August 2024. The published release contains
3,588 RGB images at 256×256 across eight species: Apple, Berry, Fig, Guava,
Orange, Plum, Persimmon and Tomato. The species label is the folder name. No per-image
health label, capture identifier, bounding box or segmentation mask is shipped in the
release; see "What the release actually contains" below, which was checked against the
downloaded archive rather than taken from the paper.

**It is not a replacement for PlantVillage's 38 fine-grained crop-condition
classes.** The project therefore retains the original PlantVillage results and
adds two independent EgyPLI tasks:
1. 8-way plant-species classification.
2. Binary healthy-vs-diseased classification.

The paper reports its own models and metrics; those are literature results,
not results produced by this repository.

## Source and licence

- Dataset DOI: https://doi.org/10.34740/kaggle/dsv/9782525
- Data descriptor: Sarhan & Shaheen, *Scientific Data* 13, 203 (2026),
  https://doi.org/10.1038/s41597-025-06539-8
- Licence stated by the data descriptor: CC BY 4.0.
- Collection: Abu-Mustafa Village, Kafr El-Sheikh, Egypt; July–August 2024.

Download the archive from the DOI/Kaggle landing page. Kaggle may require
sign-in. Keep the archive and extracted images outside Git history.

## Annotation CSV

The published paper describes a collection of healthy and diseased leaves, but the
downloaded archive carries no health label and no capture identifier. Do not infer either
from image appearance or folder names. If the authors publish per-image annotations, the
CSV below is the intake format for them; until then the species-only path in
`src/intake_egypli_archive.py` is what runs, and the health task stays unrun. The CSV must
contain these columns:

```csv
relative_path,species,health,group_id
Apple/img1.jpg,apple,healthy,apple-plant-001
Apple/img2.jpg,apple,diseased,apple-plant-001
```

The rows above are schema examples only, not actual EgyPLI labels. Use the
author-provided labels for every real row. **group_id is required** and must
identify the same plant/leaf/capture session where images are related. If the
release does not provide enough information to assign authoritative group IDs,
pause and request clarification from the dataset authors. Do not default to
one group per file: that would permit related images to cross splits and would
invalidate the leakage-aware benchmark claim.

## Validate and build leakage-aware manifests

From this project directory:

```bash
python -m src.prepare_egypli --images /path/to/EgyPLIDataset \
  --annotations /path/to/egypli_annotations.csv \
  --out data/external/egypli
```

The intake script validates paths, labels, image decodability, duplicate
content and group isolation. It writes separate species and health manifests
with deterministic grouped train/validation/test splits, plus a dataset summary.
It never copies the images into Git and never modifies PlantVillage manifests.

## Train and score both tasks

After the official images and authoritative annotation CSV have been downloaded/extracted and the manifests have been generated, run the two independent tasks:

```bash
python -m src.train_egypli --task species \
  --manifest data/external/egypli/species_manifest.csv \
  --images /path/to/EgyPLIDataset --out data/output/egypli

python -m src.train_egypli --task health \
  --manifest data/external/egypli/health_manifest.csv \
  --images /path/to/EgyPLIDataset --out data/output/egypli
```

The runner reuses this repository's MobileNetV3-Small training implementation,
selects checkpoints on validation macro-F1, and scores the held-out test split
once. It saves a task-specific checkpoint and `test_metrics.json`. Use
`--max-seconds` to make CPU runs resumable; rerun the exact same command to
continue. Use `--no-pretrained` only when pretrained ImageNet weights cannot be
obtained, and record that choice when comparing results.

## Evaluation status

No EgyPLI accuracy is published by this repository until the official archive
and its authoritative per-image annotations and group IDs are available locally
and the two held-out evaluations have actually run. Keep the existing
PlantVillage 38-class metrics in their own table.

## What the release actually contains (verified 23 Dec 2026)

Downloaded from the Kaggle API for the dataset behind the DOI, without credentials:

```
curl -sL -o egypli.zip \
  https://www.kaggle.com/api/v1/datasets/download/mahmoudshaheen1134/plant-leaf-image-dataset
```

The endpoint answers 302 and serves 62,689,778 bytes once redirects are followed. The
archive holds 3,588 JPGs, all 256x256 RGB, under `New_data/<Species>/` with filenames of
the form `IMG_YYYYMMDD_HHMMSS[_n].jpg`. Per-species counts, verified by walking the
extracted tree:

| Folder | Images |
| --- | --- |
| Apple | 519 |
| Berry | 340 |
| Fig | 508 |
| Guava | 520 |
| Orange | 547 |
| Palm | 468 |
| Persimmon | 527 |
| Tomato | 159 |

Three things the release does **not** contain, checked rather than assumed:

1. **No per-image health label.** The archive is 3,588 `.jpg` entries and nothing else:
   no CSV, no JSON, no annotation file. The paper says the collection covers healthy and
   diseased leaves, but the release does not say which image is which, so this repository
   does not run the healthy-vs-diseased task and does not invent labels for it.
2. **No plant or capture identifier.** The only capture information is the timestamp in
   the filename.
3. **The eighth folder is `Palm`, while the paper lists `Plum`.** The folder name is used
   as the class label exactly as shipped; it is not silently renamed.

## Derived capture groups

Because the release ships no group identifier, one group is defined per species and
capture minute from the filename timestamp. Images shot in the same minute are treated as
one session and never straddle train, validation and test. This is a derivation, not an
author-provided annotation, and the documentation says so.

- Capture days in the release: 4 (2024-07-02, 2024-07-10, 2024-08-12, 2024-08-13).
- Species-day groups: 9, too few for a three-way split.
- Species-minute groups: 126, between 7 and 21 per species. This is the grouping used.

`src/intake_egypli_archive.py` builds the manifest and the report:

```
python -m src.intake_egypli_archive --root data/egypli/New_data --out data/output/egypli
```

Result on this release: 2,376 train / 631 validation / 581 test images, 85 / 24 / 17
groups, zero exact duplicate images and zero near-duplicate pairs crossing splits (dHash
distance <= 4). The full report is committed at `docs/results/egypli_intake_report.json`.

## Measured species result

Trained with the repository's MobileNetV3-Small baseline, ImageNet-initialised, 224 px,
six epochs, seed 42, on the group-aware split above. Held-out test, 581 images:

Two seeds, same split and same configuration, six epochs each:

| Metric | Seed 42 | Seed 7 |
| --- | --- | --- |
| Accuracy | 0.9208 | 0.9518 |
| Macro F1 | 0.9125 | 0.9445 |
| Macro precision | 0.9155 | 0.9396 |
| Macro recall | 0.9247 | 0.9567 |

Mean accuracy across the two seeds is 0.9363 with a 3.1-point spread, which is the honest
uncertainty on a 581-image test set at this sample size. Model cost, measured on CPU at
224 px: 1,526,056 parameters, 6.24 MB checkpoint, 2.4 ms per image at batch size 8.

These are repository measurements with derived capture groups. They are not the paper's
published score and are not directly comparable to it: the paper's split is not published
at image level. The metrics files are committed at `docs/results/egypli_species_metrics.json`
and `docs/results/egypli_species_metrics_seed7.json`. The PlantVillage 38-class results
remain separate and unchanged.

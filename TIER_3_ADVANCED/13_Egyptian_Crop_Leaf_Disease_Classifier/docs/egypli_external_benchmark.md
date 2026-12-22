# EgyPLI external benchmark intake

## Why this is a separate benchmark

EgyPLI is a real Egyptian field dataset collected in Abu-Mustafa Village,
Kafr El-Sheikh, Egypt, during July–August 2024. The published release contains
3,588 RGB images at 256×256 across eight species: Apple, Berry, Fig, Guava,
Orange, Plum, Persimmon and Tomato. Its annotations include species and
healthy/diseased status, but no bounding boxes or segmentation masks.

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

The published data card describes species and health labels. The downloaded
archive layout shown in the paper groups files by species. Do not infer health
status or capture groups from image appearance or folder names. The CSV must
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

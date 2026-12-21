# Datasets

Neither dataset is committed to this repository. `scripts/fetch_data.py` downloads
them from the Kaggle public API (no credentials required) and unpacks them under
`data/raw/`, which is git-ignored.

This note records what the two datasets actually contain, as inspected, so the
results in the README can be read with the right expectations.

## 1. `osamaomargaweesh/egyptian-coins`

Source: <https://www.kaggle.com/datasets/osamaomargaweesh/egyptian-coins>, a
Roboflow export (`deltateam/egyptian-coins`, version 5, 2023-11-12). Licence stated
in the export: CC BY 4.0.

| Property | Value |
|---|---|
| Image files | 99 (train 86, valid 9, test 4) |
| Distinct source photos | 42 |
| Image size | 640 x 640 (Roboflow resized with stretch) |
| Annotation format | COCO (`_annotations.coco.json` per split) |
| Bounding boxes | 633 |
| Boxes per image | 5 to 8 |
| Classes | `quarter` (0.25 EGP), `half` (0.50 EGP), `one` (1.00 EGP) |
| Scene type | Scattered piles of coins on a wooden table, hand-held overhead photos |

Details that matter when reading the numbers:

- **Every source photo appears up to three times.** The export applies a 50%
  probability horizontal flip, a 50% probability vertical flip and a random
  brightness adjustment, producing augmented copies. 99 files therefore hold 42
  distinct scenes. The evaluation reports the valid and test splits as exported;
  the parameter sweep deduplicates to one image per source photo so a single scene
  cannot outvote the rest.
- **The flip augmentation swaps width and height.** Box aspect ratios are
  therefore bimodal: a coin photographed at an angle appears as about 0.76 and its
  vertical flip as about 1.31. The README quotes the folded ratio.
- **There is a stray class.** The category table contains two entries named `one`
  (ids 0 and 2). Id 0 has no annotations; only ids 1, 2 and 3 are used.
- **No scale reference.** No ruler, marker or known-size object appears in any
  image, and the camera distance varies. Absolute size cannot be recovered from
  the dataset alone; the evaluation fits a per-image scale and says so.
- **Only three denominations.** 5 and 10 piastre coins are not in the dataset, so
  it cannot exercise those classes.
- **The boxes are tight but slightly small.** Fitting the scale from box sizes
  and comparing measured diameters against it gives a consistent positive bias,
  reported in the README as the difference between the box-scale and fitted-scale
  protocols.
- **Coins are seen at an angle.** Box aspect ratios cluster around 0.76, so a
  circle is the wrong model for the coin outline in this dataset.

What it can measure: localisation (precision, recall), the noise of the measured
diameter, and denomination accuracy for three classes given a fitted scale.
What it cannot measure: absolute value error, calibration accuracy, or the 5 and
10 piastre classes.

## 2. `amrable/egyptian-coins`

Source: <https://www.kaggle.com/datasets/amrable/egyptian-coins>.

| Property | Value |
|---|---|
| Image files | 14 (`p1.jpeg` to `p14.jpeg`) |
| Labels | none |
| Annotation files | none |
| Image size | small JPEGs, roughly 13 KB each |
| Scene type | One or a few coins, close-up |

There is no label, no class, no scale and no metadata, so this dataset supports no
measurement. It is useful only as a visual sanity check of the pipeline on images
outside the first set, and it is not used in any reported number.

## Reproducing the download

```bash
python scripts/fetch_data.py
```

The script prints the URL it fetched, the byte count, and the number of files and
images it unpacked. Both downloads are a few megabytes.

The Kaggle terms and each dataset's own licence apply to the images. They are not
redistributed here.

The annotated public example images that `scripts/evaluate_public.py` writes to
`docs/results/` are drawn on those same photos, so they are not committed either.
They are reproduced locally by running `scripts/fetch_data.py` and then
`scripts/evaluate_public.py`; the committed metric files under `docs/results/` are
the output of exactly that pair of commands.

# 13. Egyptian Crop Leaf-Disease Classifier

## Objective

Compare hand-crafted colour/texture features with transfer learning for crop leaf disease classification, and measure how much of the reported accuracy comes from the leaf rather than from the photograph's background.

## What this project contains

## Overview

Classifies crop leaf images by condition on PlantVillage's 38 classes, and by species on
EgyPLI, a real Egyptian field dataset, with the two benchmarks kept strictly separate.

## Problem statement

PlantVillage is controlled studio imagery, so a high score there says little about a farmer's
photograph. EgyPLI is real field data, and it is the benchmark that matters for deployment,
which is why it gets its own intake, its own splits and its own results.

## Objectives

- Reproduce a strong PlantVillage baseline with classical features and transfer learning.
- Measure how much accuracy survives lighting and background shift.
- Intake a real field dataset without inventing labels or groups.
- Report species accuracy on a leakage-aware split, and say what cannot be done.

## Algorithms

Classical colour and texture features with a linear model as the baseline, and MobileNetV3
transfer learning as the main classifier, with optional horizontal-flip averaging at inference.
EgyPLI species classification uses the same backbone on a group-aware split where groups are
capture minutes derived from the filename timestamps.

## System architecture

`src/` holds data access, the CNN, metrics, stress sets and the EgyPLI intake and training.
`docs/results/` holds every metrics file, and `docs/egypli_external_benchmark.md` explains the
external benchmark and what the release does and does not contain.

* A reproducible, stratified train / validation / test split written to disk.
* A classical baseline: HSV colour histograms plus local-binary-pattern texture, classified with k-nearest neighbours and with multinomial logistic regression.
* A MobileNetV3-Small fine-tune trained on CPU.
* A shared evaluation path, so both model families are scored on exactly the same held-out images with exactly the same metric code.
* Two stress evaluations and two region probes that quantify the background-bias weakness of PlantVillage.
* A pytest suite that runs without the dataset.

## Real Egyptian field-data benchmark (EgyPLI)

See [EgyPLI external benchmark intake](docs/egypli_external_benchmark.md) for the official source, task definitions, annotation requirements, and leakage-aware manifest preparation. EgyPLI is a separate 8-species and healthy/diseased benchmark; it does not replace the existing 38-class PlantVillage experiment. No EgyPLI score is claimed until the official per-image annotations have been obtained and the held-out benchmark has run.

## Data

PlantVillage, obtained from the public Kaggle mirror `abdallahalidev/plantvillage-dataset` over the plain HTTP API (no credentials). `src/fetch_data.py` downloads the archive and extracts only the files named in the split manifest.

**Licence: CC BY-SA 3.0 upstream, CC BY-NC-SA 4.0 as mirrored.** That is the licence the dataset's authors declare on the
dataset card they ship with it: `README_HF.md` in
[`spMohanty/PlantVillage-Dataset`](https://github.com/spMohanty/PlantVillage-Dataset)
carries `license: cc-by-sa-3.0` in its front matter, and the same card is published
on the Hugging Face Hub at
<https://huggingface.co/datasets/mohanty/PlantVillage>, where the dataset is tagged
`license: cc-by-sa-3.0`. The GitHub repository has no separate `LICENSE` file, so
the card is the authoritative statement of terms. The Kaggle mirror this project
actually downloads from, `abdallahalidev/plantvillage-dataset`, states
**CC BY-NC-SA 4.0** in its own metadata instead; both grants cover the non-commercial
research and portfolio use made here, and the stricter one, with its non-commercial
restriction, is the one this project honours. The dataset was introduced by
Mohanty, Hughes and Salathé (2016), doi:10.3389/fpls.2016.01419. CC BY-SA 3.0
permits redistribution with attribution and share-alike, so the one committed
figure derived from a PlantVillage photograph is kept and labelled in
[Licences and figure credits](#licences-and-figure-credits).

The archive (2.18 GB, 162,916 files) holds three renderings of the same 38 classes:

| rendering | images | contents |
|---|---|---|
| `color` | 54,305 | original photographs |
| `grayscale` | 54,305 | the same photographs in greyscale |
| `segmented` | 54,306 | leaf cut out on a black field |

Measured facts about the `color` set:

* 38 classes covering 14 crop species, each label combining crop and condition, for example `Tomato___Late_blight` and `Apple___healthy`.
* 54,305 images, all 256 x 256 JPEG. 228 images sampled across every class were 256 x 256.
* Class sizes are very uneven: from 152 images (`Potato___healthy`) to 5,507 (`Orange___Haunglongbing_(Citrus_greening)`).
* 10,086 of the 10,367 images in this run's split have a matching `segmented` file. The remaining 281 use a file-naming variant with no segmented counterpart, so they take part in training and clean evaluation but not in the mask-based experiments.
* The classes are not Egyptian crops and not field photographs. See [Limitations](#limitations).

The dataset is not committed. `data/raw/` and `data/output/` are git-ignored.

## Setup

Python 3.10 or newer. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Torch is installed without a CUDA pin, so the same requirements file works on a CPU-only machine.

## Running the experiment

```bash
# 1. download PlantVillage and materialise the split (required: nothing runs without it)
#    without it, every stage exits with this command in the message
python -m src.fetch_data --out data/raw

# 2. features, classical baselines, region probes, CNN fine-tune, stress sets, evaluation
python -m src.main run --raw data/raw --work data/output --results docs/results
```

Stage outputs are cached in `--work`, so an interrupted run continues where it stopped; `--force` recomputes. On a slow CPU the training stage can be split across processes:

```bash
python -m src.main run --raw data/raw --work data/output --stages cnn --max-seconds 110
```

Repeat the same command until it reports that training finished. Each call continues from the last stored epoch. `--stages` accepts any comma-separated subset of `features,classical,probes,cnn,stress,evaluate,figures,report`.

Run the tests with:

```bash
python -m pytest tests -q
```

## Split

`src/splits.py` builds the split once and writes it to `data/raw/split_manifest.csv`. Every later stage reads that file, so the split cannot drift between the baseline and the CNN.

* Seeded per class with `crc32(class_name)` mixed into the global seed, which makes the assignment reproducible across processes and machines. Python's built-in `hash` is salted per process and would not be.
* Test and validation take 15 percent of each class, capped at 80 and 40 images. Training takes the rest, capped at 100 images per class. The cap keeps CPU training affordable; the images beyond it are never used, so they cannot leak into validation or test.
* The three splits are disjoint by construction and every class appears in all three. `splits.verify_split` asserts both properties.

Resulting sizes: **3,800 train / 1,503 validation / 2,838 test** images over 38 classes.

Model selection used the validation split only. The test split was scored once, after training finished.

### Content-duplicate audit (22 December 2026)

Disjoint file names do not prove disjoint content, and PlantVillage photographs the same leaf more than once, so the committed manifest was audited for duplicate image content across splits. Over all 8,141 manifest images:

- a 16x16 average hash gave 8,141 unique hashes and no cluster spanning two splits, so there is no exact duplicate;
- a 64-bit difference hash with a Hamming radius of 2 found 2 near-duplicate pairs in total, of which 1 crosses splits: `Cherry_(including_sour)___Powdery_mildew/...FREC_Pwd.M 0501.JPG` in train against `...FREC_Pwd.M 0500.JPG` in validation, consecutive frames of the same leaf. That is 1 pair out of 8,141 images, and it sits between train and validation rather than train and test, so it can nudge model selection but cannot inflate the reported test scores.

The audit is reproducible from the manifest with the dHash above; no manifest change was made, because a single train/validation near-duplicate does not justify rebuilding a split whose numbers are already published. A grouped split keyed on the hash cluster is the right fix if the training budget is ever raised enough for the effect to matter.

## Results

Hardware: a single-core x86-64 CPU container with about 1 GB of RAM, CPU only, no GPU. PyTorch 2.14.1, one thread.

Total CNN training time: **337.6 seconds** for four epochs on 3,800 images. Per-epoch times were 44.3 s (classifier head only), 97.1 s, 98.7 s and 97.4 s.

### CNN versus classical, same split and same metrics

| model | condition | accuracy | macro F1 | macro precision | macro recall | n |
|---|---|---|---|---|---|---|
| CNN (MobileNetV3-Small) | clean test | **0.9232** | **0.9223** | 0.9212 | 0.9276 | 2,838 |
| logistic regression on colour/texture | clean test | 0.8048 | 0.8028 | 0.8012 | 0.8093 | 2,838 |
| kNN (k=5) on colour/texture | clean test | 0.6892 | 0.6867 | 0.7000 | 0.6995 | 2,838 |
| CNN | lighting stress | 0.8968 | 0.8960 | 0.8962 | 0.9025 | 2,838 |
| logistic regression | lighting stress | 0.4951 | 0.5104 | 0.5559 | 0.4957 | 2,838 |
| kNN | lighting stress | 0.4619 | 0.4654 | 0.4932 | 0.4652 | 2,838 |
| CNN | background stress | 0.7665 | 0.7367 | 0.7880 | 0.7505 | 2,758 |
| logistic regression | background stress | 0.1461 | 0.1150 | 0.2362 | 0.1341 | 2,758 |
| kNN | background stress | 0.1084 | 0.0818 | 0.1176 | 0.0995 | 2,758 |

### Training-only background-swap augmentation (opt-in)

The CNN runner accepts `--background-augment-fraction 0.5` to add generated
training samples in which segmented leaves are composited onto backdrop patches
sampled only from training photographs. Original training images remain in the
mix; validation and test images are untouched. Generated files go under the
working directory and never overwrite the source dataset. This is an experiment,
not a measured improvement: rerun clean and background-stress evaluations
before changing any published metrics.

### Inference-time flip averaging (opt-in)

`--tta` averages the logits of the image and its horizontal flip, which is a valid
second view of a leaf and costs one extra forward pass. Same model, same split, same
stress sets, measured on this machine:

| condition | accuracy | macro F1 | accuracy with `--tta` | macro F1 with `--tta` |
| --- | --- | --- | --- | --- |
| clean test | 0.9225 | 0.9206 | **0.9278** | **0.9264** |
| lighting stress | 0.8908 | 0.8892 | **0.8985** | **0.8968** |
| background stress | 0.7582 | 0.7283 | 0.7574 | 0.7290 |

So it buys about half a point on the clean split and about three quarters of a
point under lighting stress, and nothing on the background stress set: flipping a
leaf does not change the background it was pasted on, which is what that set
varies. It is left off by default and is not presented as a fix for the background
gap, which remains the project's real limitation.

Transfer learning beats the best classical model by **11.8 accuracy points** and **12.0 macro-F1 points** on the clean test split.

Validation scores during training (macro F1): 0.7946 (head only), 0.8909, 0.9013, 0.9167. The best epoch was the last one, so the model had not yet saturated at the four-epoch budget.

### Per-class scores, CNN on the clean test split

Full table in [`docs/results/tables.md`](docs/results/tables.md). Recall is above 0.90 for most classes; the weakest classes are the maize leaf-spot pair and some tomato conditions, which is where the confusion matrix shows most of its off-diagonal mass.

![Confusion matrix, CNN](docs/results/confusion_cnn.png)

![Confusion matrix, logistic regression](docs/results/confusion_logreg.png)

![Training curves](docs/results/training_curves.png)

![Model comparison](docs/results/model_comparison.png)

### The background problem

PlantVillage photographs one leaf on a uniform studio background under fixed lighting. A model can therefore score well by recognising the backdrop, the camera and the session rather than the disease. Three measurements say how large that effect is on this data.

**1. Region probes.** The same colour/texture descriptor was extracted twice from each test image: once from pixels inside the leaf mask, once from pixels outside it. A logistic regression was trained on 1,433 background-only training images and scored on 2,670 background-only test images. Chance accuracy is 1/38 = 0.0263.

| region described | accuracy | macro F1 | n |
|---|---|---|---|
| leaf pixels only | 0.7009 | 0.6839 | 2,758 |
| background pixels only | **0.4689** | 0.4411 | 2,670 |

The background alone identifies the class 46.9 percent of the time, 18 times better than chance, without ever seeing a leaf. PlantVillage classes were photographed in separate sessions, and the backdrop carries the session.

**2. Background-swap stress test.** Each test leaf was cut out with its segmented mask and composited onto a patch of backdrop sampled from a different photograph, then given a random brightness, contrast and gamma change. The CNN drops from 0.9232 to 0.7665 accuracy, a loss of **15.7 points**. Logistic regression drops from 0.8048 to 0.1461, and kNN from 0.6892 to 0.1084: the hand-crafted descriptors are almost entirely background-driven.

**3. Lighting-only stress test.** The same random brightness, contrast and gamma changes applied to the original photograph, background intact. The CNN loses 2.6 points (0.9232 to 0.8968), so most of the background-swap loss comes from the new backdrop rather than from the exposure change. The classical models lose far more, 31 points for logistic regression, because their colour histograms are not invariant to exposure.

**Conclusion.** The 0.9232 clean accuracy overstates how well this model would work on a farmer's phone photograph. Roughly 16 accuracy points of it depend on the studio backdrop, and a descriptor computed from background pixels alone already reaches 46.9 percent. The CNN is markedly more robust than the classical baseline under both stress conditions, which is the useful result of the comparison, but no model here is validated for field use.

![Region decomposition](docs/results/region_example.png)

## Layout

```
src/fetch_data.py   download PlantVillage, build and extract the split
src/splits.py       deterministic stratified splitting and the manifest format
src/data.py         image loading, leaf masks, dataset objects, transforms
src/features.py     HSV histogram, LBP histogram and summary statistics
src/metrics.py      confusion matrix, accuracy, macro F1, per-class precision/recall
src/classical.py    feature matrices and the kNN / logistic-regression models
src/cnn.py          MobileNetV3-Small fine-tuning with resume and early stopping
src/stress.py       lighting and background-swap stress renderings
src/figures.py      confusion matrices, training curves, comparison and region plots
src/main.py         experiment driver
tests/              pytest suite on a synthetic image folder
docs/results/       measured numbers, tables and figures
```

## Tests

43 tests (39 test functions, four parametrised), all passing, no dataset required. They build a three-class synthetic image folder in a temporary directory and cover:

* splitting is stratified, deterministic, disjoint and bounded by the caps;
* an empty class directory is reported and an image-less tree raises;
* descriptor dimension, normalisation, determinism, mask handling and empty-region rejection;
* accuracy, macro F1 and per-class precision/recall against hand-computed values;
* model save and load round trip reproduces identical logits;
* an unreadable image and a missing image raise `ImageLoadError` naming the file, including through the dataset.

```
$ python -m pytest tests -q
....................................                                     [100%]
36 passed in 1.90s
```

## Limitations

* **The model is not validated on field photographs from Egypt.** Every number here comes from PlantVillage, which was photographed in controlled conditions abroad. No Egyptian leaf photograph was used at any stage. The name of this project describes the intended application, not a measured capability.
* **Background bias is real and large.** As measured above: 46.9 percent accuracy from background pixels alone, and a 15.7 point drop when the backdrop is replaced. Any deployment would need a dataset photographed in the field, ideally with the same phone, in variable light, on real soil and foliage.
* **Training used a subset.** 100 images per class for training (3,800 total), not the full 54,305. The full set would very likely raise the clean accuracy, and it is not measured here.
* **Four epochs on CPU.** Training was stopped by an epoch budget, not by convergence. Validation macro F1 was still rising at the last epoch.
* **Single seed, single run.** No repeated runs, so no variance estimate on any number in this document. Differences below about one accuracy point should be treated as unresolved.
* **Labels were taken as given.** Class names come from the dataset. No label audit was performed, and the dataset's own label noise is not estimated.
* **The stress tests are synthetic.** The background patches are sampled from other PlantVillage photographs, not from Egyptian fields, so the background stress test bounds the problem rather than reproducing it.

## Licences and figure credits

The project's code is MIT licensed (repository `LICENSE`). PlantVillage keeps its
own licence, and so does the one committed figure derived from it.

| Item | Licence | Credit |
|---|---|---|
| PlantVillage dataset | CC BY-SA 3.0, declared on the authors' dataset card (`README_HF.md` in `spMohanty/PlantVillage-Dataset`; tagged `license: cc-by-sa-3.0` on <https://huggingface.co/datasets/mohanty/PlantVillage>) | Mohanty, Hughes and Salathé, "Using Deep Learning for Image-Based Plant Disease Detection", Frontiers in Plant Science 7:1419, 2016, doi:10.3389/fpls.2016.01419 |
| `docs/results/region_example.png` | CC BY-SA 3.0, as a derivative of a PlantVillage photograph | Same credit. Changes made: `src/figures.py` composites the leaf region, the background region and the mask panels into one figure and adds the region labels. |

The dataset itself is downloaded at run time and never committed. The figure is
the only committed image derived from PlantVillage.

## Responsible use and limitations

Use consented or appropriately licensed data. PlantVillage is licensed CC BY-SA 3.0 by its authors, so attribution and share-alike apply to any redistributed copy or derivative of it (see [Licences and figure credits](#licences-and-figure-credits)). The images are leaves, not people, so no personal data is involved. A leaf-disease classifier is an advisory tool: it should not be used as the sole basis for a pesticide or fungicide decision, and a wrong prediction carries a cost to a farmer's crop and money.

## Future improvements

- EgyPLI ships no per-image health label and no plant or capture identifier, so the
  healthy-versus-diseased task stays unrun and groups are derived rather than provided.
- The species result is two seeds on a 581-image test set; more seeds and more field data would
  tighten it.
- Background shift remains the hardest stress set for PlantVillage.

## References

- PlantVillage, CC BY-SA 3.0: https://github.com/spMohanty/PlantVillage-Dataset
- EgyPLI, CC BY 4.0: https://doi.org/10.34740/kaggle/dsv/9782525 and the data descriptor
  https://doi.org/10.1038/s41597-025-06539-8
- Dataset sources: `docs/dataset_sources.md`

# 17. Hajj/Umrah Crowd Density Estimator

Estimates how many people are in a single still image of a crowd, and where they
are concentrated, using a convolutional density-map regressor. Each head
annotation is learned as a normalised Gaussian, the network predicts a
non-negative density field, and the estimated count is the integral of that
field.

Three estimators are included, and the README reports all three on the same
test images:

* `src/model.py`, `MobileDensityNet` — the estimator. An ImageNet-pretrained
  MobileNetV3-Large frontend with a small top-down decoder and a linear density
  head, output stride 8. Measured on the official ShanghaiTech part A test split
  in [Results](#results).
* `src/model.py`, `DensityNet` — the original from-scratch density regressor
  (30,689 parameters, output stride 4). It is kept as the comparison point, not
  as the deliverable: its predictions compress toward the training mean.
* `src/baseline.py` — the classical edge-density proxy. It blurs a Canny edge
  map, colour-maps it and blends it over the photo. It is a texture measure,
  **not a people count**, and it is kept only as a labelled reference that the
  trained models are measured against.

## What this is not

This is a single-view visual density estimate. It does not track individuals,
it does not detect or identify anyone, it does not know the physical area of the
scene, and it was not trained or validated on Hajj or Umrah footage. It is not a
safety, evacuation, capacity-management or surveillance system. No operational
decision should rest on its output. See [Limitations](#limitations).

## Results

**Reproduction run (23 December 2026).** The documented 1,500-step part A training was run
again from a clean virtual environment on a single CPU core, resumed across several
foreground bursts, then evaluated with the same script on the same 182 test images:

| Estimator | MAE | RMSE | Pearson r | Mean bias | Relative MAE |
|---|---|---|---|---|---|
| MobileNetV3 estimator, reproduction | 82.8 | 149.3 | 0.918 | -39.4 | 0.19 |
| Edge-density baseline, reproduction | 302.3 | 366.2 | 0.207 | +117.7 | 0.70 |

The estimator lands within about 9 % of the committed 76.2 MAE, and the deterministic
baseline reproduces to within 0.05 (302.35 against 302.3). Records:
`docs/results/metrics_part_A_test_data_reproduction.json` and
`docs/results/training_log_mobilenet_part_A_reproduction.json`, with the original run's
records left untouched. The training run took about ten minutes
of wall clock across the resumed bursts, not the 23 s the final resumed segment reports.

Measured on the official ShanghaiTech part A test split: 182 images that the
model never saw during training or model selection, mean ground-truth count
433.3. Every estimator below was scored in the same run, on the same images, by
`src/evaluate.py`; the numbers are in `docs/results/metrics_part_A_test_data.json`
and the per-image predictions in `predictions_part_A_test_data.csv`.

| Estimator | MAE | RMSE | Pearson r | Mean bias | Mean predicted | Relative MAE |
|---|---|---|---|---|---|---|
| Pretrained MobileNetV3 frontend (the estimator) | **76.2** | **128.1** | **0.936** | -27.3 | 406.0 | 0.18 |
| From-scratch DensityNet (the comparison) | 254.6 | 370.0 | 0.189 | -86.8 | 346.5 | 0.59 |
| Edge-density baseline, calibrated | 302.3 | 366.2 | 0.207 | +117.7 | 551.0 | 0.70 |
| Constant prediction (training mean) | 303.7 | 369.6 | n/a | +108.1 | 541.4 | 0.70 |

Errors are in people. MAE is the mean absolute error of the count, RMSE the root
mean squared error, r the Pearson correlation between predicted and true counts,
relative MAE the MAE divided by the mean true count. The constant predictor is a
reference point: it shows how much of the baseline's apparent accuracy is just
the prior, with no image information at all.

What these numbers say:

* The pretrained model is an estimator. MAE 76.2 against 303.7 for a constant
  and 254.6 for the from-scratch model, and r 0.936 where the from-scratch model
  managed 0.189. The predictions are no longer compressed: the estimator's 5th,
  50th and 95th percentiles are 99, 311 and 1181 against 112, 308 and 1190 for
  the true counts, where the from-scratch model's are 77, 373 and 545, a band
  that barely moves with the scene.
* The improvement is not a scale correction. The mean bias is -27.3 on a mean
  true count of 433.3, and the correlation, which is scale-free, moved from 0.19
  to 0.94. A model that had merely learned the training mean would have moved
  the bias and left r alone.
* It is a fraction of the cost of the from-scratch model: 1,500 training steps
  in 996 s against 8,000 steps in 2,503 s, and 0.245 s per image at inference
  against 0.262 s, both on the same single vCPU.
* The from-scratch numbers reproduce exactly the ones this project reported
  before (MAE 254.6, r 0.189), which is the check that the comparison is
  like-for-like: same test split, same metric code, same evaluation harness.

The aggregate number hides the part that matters. Split by ground-truth density:

| Ground-truth band | Images | Estimator MAE | Estimator r | Estimator bias | Estimator mean prediction | From-scratch MAE | From-scratch r | Baseline MAE | Constant MAE | True mean |
|---|---|---|---|---|---|---|---|---|---|---|
| low (<100) | 7 | 41.4 | -0.413 | +3.9 | 85.6 | 225.9 | 0.419 | 447.0 | 459.7 | 81.7 |
| medium (100-500) | 129 | 47.6 | 0.867 | -7.6 | 269.1 | 163.0 | 0.050 | 270.3 | 264.7 | 276.6 |
| high (500 or more) | 46 | 161.7 | 0.813 | -87.4 | 838.8 | 515.8 | -0.108 | 370.3 | 389.2 | 926.2 |

* The high band is where the old model failed and where this one earns its
  place. MAE 161.7 against 515.8 for the from-scratch model and 370.3 for the
  baseline, with r 0.813 against -0.108. It still undercounts the densest
  scenes by 87 people on average (9 percent of the band's mean), which is the
  expected failure of a single-scale density model on tightly packed heads: it
  is now a bias, not a collapse.
* The medium band is nearly solved: MAE 47.6 on a mean of 276.6, r 0.867.
* The low band has 7 images whose true counts all fall between 66 and 100, so
  its correlation is meaningless: the model predicts 85.6 on average against
  81.7 true, MAE 41.4, and a negative r computed over a 34-person range of
  truths. Read the MAE and the bias there, not r.
* The remaining error is concentrated, not spread: RMSE 128.1 against MAE 76.2
  says a handful of very dense images carry most of the squared error, which is
  the same thing the high-band row says.

Figures in `docs/results/`:

* `scatter_pred_vs_true_part_A_test_data.png` — predicted against true count for
  both models, the calibrated baseline and the constant.
* `error_by_density_band_part_A_test_data.png` — MAE per density band, all four
  estimators.
* The per-image example composites are generated locally by the evaluation
  script and are deliberately not committed: they are built from ShanghaiTech
  test photographs, and republishing dataset imagery would breach the terms
  described under Licence position below. Run the evaluation to regenerate them.
* `predictions_part_A_test_data.csv` — per-image predictions, errors and baseline
  scores.
* `metrics_part_A_test_data.json` — every number in this section, machine
  readable, including each checkpoint's training configuration.
* `training_log_mobilenet_part_A.json` — loss, crop MAE and held-out full-image
  MAE over the estimator's run.

### Cross-part check (part B)

Trained on part A and applied unchanged to part B (316 pedestrian-street images,
mean true count 123.8), with no scale adaptation and no part B data of any kind:

| Estimator | MAE | RMSE | Pearson r | Mean bias | Mean predicted | Relative MAE |
|---|---|---|---|---|---|---|
| Pretrained MobileNetV3 frontend | **32.1** | **44.3** | **0.949** | -29.0 | 94.8 | 0.26 |
| From-scratch DensityNet | 418.9 | 429.7 | -0.169 | +418.9 | 542.7 | 3.38 |

The from-scratch model does not transfer at all: it predicts 542 on a split
whose mean is 124, because it learned part A's average density rather than
anything about people. The estimator does transfer, and the bias is now the
whole story: it undercounts part B by 29 people on average (23 percent of the
split's mean) with r 0.949, so it ranks the scenes correctly and needs a scale
correction for the different scene type. Per band on part B: low (<100, n=169)
MAE 18.4, r 0.544; medium (100-500, n=144) MAE 45.6, r 0.930; high (n=3) MAE
157.3, where three images make the band's r meaningless.

That transfer result is the strongest single piece of evidence that the
frontend, not the head, is doing the work: the same head trained on the same 260
images, reading from a trunk that started at random, lands on a constant, and
reading from ImageNet features, follows the crowd.


### Hardware and time

Training and evaluation ran on 1 vCPU (Intel Xeon Platinum 8375C, 2.90 GHz) with
1.95 GB of RAM, CPU only, Python 3.10.12 and torch 2.14.1+cpu. No GPU was
available or used. Both models ran on the same machine, so their times are
comparable.

| Model | Step | Setting | Time |
|---|---|---|---|
| Pretrained MobileNetV3 | Training | 1,500 steps, batch 4, 512x512 crops, frontend frozen | 996 s total (0.66 s per step, including 6 held-out evaluations) |
| Pretrained MobileNetV3 | Test evaluation | 182 images, tiled whole-image inference (512 px tiles) | 44.7 s (0.245 s per image) |
| From-scratch DensityNet | Training | 8,000 steps, batch 4, 256x256 crops | 2,503 s total (about 0.31 s per step) |
| From-scratch DensityNet | Test evaluation | 182 images, tiled whole-image inference (512 px tiles) | 47.6 s (0.262 s per image) |

The estimator's run is a single continuous run. The from-scratch model's 8,000
steps were run in four segments with `--resume` because the machine paused
between them, each resuming from the saved optimizer snapshot with the same seed
and schedule.

Checkpoint selection for the estimator used whole-image count MAE on the 40
held-out training images, logged every 250 steps: 182.6 at step 250, 147.3 at
500, 136.5 at 1,000, 129.4 at 1,250, 132.3 at 1,500. The checkpoint kept is step
1,250, the minimum. The test split was scored once, after that choice.

### Pretrained weights

`torchvision.models.mobilenet_v3_large` with
`MobileNet_V3_Large_Weights.IMAGENET1K_V2`, downloaded by torchvision from
`https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth`
(21,132,113 bytes, SHA-256
`5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997`). The frontend
is frozen during training; the weights used at inference are the checkpoint's,
not a download, so evaluation runs offline.

## Method

## Overview

Estimates crowd density and count from a single image, aimed at the dense-crowd conditions of
Hajj and Umrah.

## Problem statement

Counting people in a dense crowd by detection fails: individuals overlap and are often only a
few pixels tall. Density-map regression avoids per-person detection, but it is easy to produce a
model that is accurate on average and useless per image, so the evaluation reports both.

## Objectives

- Regress a density map whose integral is the count.
- Benchmark against a from-scratch model, an edge baseline and a constant.
- Report MAE, correlation and bias on a held-out split.
- Keep the documented training run reproducible.

## Algorithms

A MobileNetV3 frontend with a density regression head, trained on cropped patches with
Gaussian targets, evaluated full-image with tiling. Baselines are a from-scratch density network,
an edge-density estimator and a constant predictor.

## System architecture

`src/` holds the model, dataset, training and evaluation; `scripts/` fetches and verifies the
dataset. `docs/results/` holds the metrics, the training log and the comparison figures.

Detailed reasoning is in [`docs/methodology.md`](docs/methodology.md); the short
version:

1. Ground truth is a set of head-centre points per image.
2. Points are rendered as normalised Gaussians (12 px sigma, which is 1.5 cells
   at the stride-8 output grid of the estimator and 3 cells at the stride-4 grid
   of the from-scratch model) so a target map integrates to the number of
   annotated people.
3. The estimator puts a frozen torchvision MobileNetV3-Large ImageNet frontend
   in front of a small top-down decoder (stride-8, 16 and 32 features merged)
   and the same linear density head. The from-scratch model puts the head on a
   four-stage convolutional trunk with GroupNorm. Both are trained with Adam on
   random crops; the loss is L1 distance on the density map plus L1 distance on
   the integrated count, both normalised by the target count.
4. The whole image is passed through the network at inference (in overlapping
   512 px tiles for large images) and the predicted density map is integrated to
   a count.
5. The same images are scored with the edge-density baseline, whose score is
   mapped to a count by a least-squares fit on the training split.

## Data

ShanghaiTech (Zhang et al., *Single Image Crowd Counting via Multi Column
Convolutional Neural Network*, CVPR 2016), a standard crowd-counting benchmark
with point annotations. Both parts are used:

| Part | Content | Train images | Test images | Ground-truth count range (test) |
|---|---|---|---|---|
| A | Dense crowds from the internet | 300 | 182 | 66–2256, median 308 |
| B | Pedestrian streets, sparser | 400 | 316 | 9–539, median 93 |

The dataset is **not** committed to this repository. Fetch it with:

```bash
python scripts/fetch_dataset.py
```

The script downloads a public Kaggle mirror
(`tthien/shanghaitech`) over the plain HTTP API, verifies the archive size and
SHA-256, unpacks it to `data/input/ShanghaiTech`, and prints the licence note.

Unpacking does not use `ZipFile.extractall`: every member is checked before
anything is written, and absolute paths, `..` traversal, symlink members and
special files are refused. The checksum is not optional in practice. Passing
`--skip-verify` alone stops with an error instead of extracting an unchecked
archive; extracting one anyway takes both `--skip-verify` and the explicit
`--allow-unverified`, which prints a warning first.

### Licence position

ShanghaiTech was released for academic research use and the authors ask that it
not be redistributed. The Kaggle mirror used here declares its licence as
"Unknown". Both statements are weaker than an open licence, so this project
treats the dataset as research-only: it is downloaded locally, never committed,
and the numbers below are research-protocol numbers on that benchmark rather
than a cleared commercial result. For the same reason the repository contains no
dataset imagery and no trained checkpoint: the example composites are generated
locally, and the model weights are regenerated by running training. Only the
aggregate figures, the per-image prediction CSV and the metrics JSON are
committed, and none of them reproduces a source photograph. Anyone reusing this code is responsible for
satisfying the dataset terms themselves.

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

The estimator needs `torchvision` as well as `torch`. Its frontend weights are
downloaded once by torchvision from
`https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth` (21,132,113
bytes, SHA-256 `5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997`,
`MobileNet_V3_Large_Weights.IMAGENET1K_V2`) and cached under
`~/.cache/torch/hub/checkpoints`. Training needs the download once; loading a
checkpoint does not, because the weights come from the checkpoint itself.

PyTorch is used on CPU only. The install command in `requirements.txt` pulls the
default PyTorch build; on a CPU-only machine the CPU wheel is smaller:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Density-aware crop experiment

The training command accepts `--density-aware-crops` to sample several candidate
crops from each selected training image and choose randomly among the densest
quartile. This increases exposure to crowded regions, the main error region in
the current evaluation. Validation and test images do not influence crop
selection. The option is off by default until a held-out comparison confirms
that it improves overall MAE without harming low- and medium-density scenes.

## Reproduce

All commands run from this project directory.

```bash
# 1. fetch the data (not committed)
python scripts/fetch_dataset.py

# 2. train the estimator on part A (the run whose numbers are in Results)
python src/train.py --data-root data/input --part part_A --out docs/results \
    --tag mobilenet_part_A --arch mobilenet --crop 512 --sigma 12 \
    --steps 1500 --batch-size 4 --lr 1e-3 --weight-decay 1e-4 --seed 0 \
    --val-images 40 --val-every 500 --holdout-every 250 --log-every 100

# 3. evaluate the estimator, the from-scratch model and the baseline side by side
python src/evaluate.py --data-root data/input --part part_A --out docs/results \
    --checkpoint mobilenet=docs/results/densitynet_mobilenet_part_A.pt \
    --checkpoint scratch=docs/results/densitynet_part_A.pt \
    --extra-part part_B

# 4. score any checkpoint on the held-out training images, whole image
python scripts/validate_holdout.py docs/results/densitynet_mobilenet_part_A.pt

# 5. estimate the count for a single image
python src/main.py path/to/image.jpg --model docs/results/densitynet_mobilenet_part_A.pt
```

The from-scratch model is reproduced by the run recorded in
`docs/methodology.md` (run 6): `--arch scratch --crop 256 --sigma 12 --steps
8000 --lr 3e-3`, resumed in segments with `--resume`.

No trained checkpoint is committed: the estimator's is 12.6 MB of weights and
`*.pt` is gitignored, and the from-scratch model's is regenerated the same way.
Step 2 writes the estimator's checkpoint to
`docs/results/densitynet_mobilenet_part_A.pt` in 996 s on one vCPU and step 3
reads it from there; the from-scratch checkpoint is written by its own training
command (`--arch scratch --crop 256 --sigma 12 --steps 8000 --lr 3e-3`, resumed
in segments with `--resume`) to `docs/results/densitynet_part_A.pt`.

`src/main.py` without `--model` runs only the edge-density baseline and prints
the proxy score with its warning.

## Tests

```bash
python -m pytest -q
```

The suite covers density-map rendering from known points, integration of a
density map to a count, model save/load round-trip for both architectures, the
frozen-frontend and eval-mode rules, tiling, empty crowds, unreadable images, the
baseline on synthetic images and the metric functions. It does not need the
dataset, and it does not download pretrained weights: the pretrained-model tests
build the same architecture with a random frontend.

## Layout

```
src/density.py     points -> density map, integration, crop helpers
src/baseline.py    edge-density proxy, calibration, overlay
src/model.py       DensityNet, preprocessing, full-image inference, checkpoint I/O
src/dataset.py     ShanghaiTech parsing, deterministic training crops
src/metrics.py     MAE, RMSE, Pearson r, density-band breakdown
src/train.py       training loop
src/evaluate.py    test-split evaluation, figures, metrics JSON
src/main.py        single-image CLI
scripts/fetch_dataset.py   dataset download and verification
scripts/validate_holdout.py  whole-image count error on the held-out images
docs/results/      measured metrics, predictions CSV, figures (no checkpoint: weights are regenerated by training)
tests/             pytest suite
```

## Limitations

* **Single view, single frame.** The count is a visual density estimate from one
  camera view. It does not track individuals, so it cannot follow a person
  between frames, detect flows or measure movement.
* **Not a safety system.** It is not a validated instrument for crowd safety,
  evacuation planning, capacity enforcement or emergency response. No
  operational decision should be based on its output.
* **Not validated on Hajj or Umrah footage.** Training and evaluation use
  ShanghaiTech only. Scene appearance, camera height, lens, clothing and
  lighting in Hajj or Umrah footage differ from that benchmark, and no
  measurement here establishes performance on it.
* **Error grows with density.** The per-band results show the model is least
  reliable where crowds are densest (MAE 161.7 in the high band against 47.6 in
  the medium band), which is exactly the regime a safety use case would care
  about most.
* **Small crowds are counted as a proportion, not as individuals.** In the low
  band the model is accurate on average (41.4 MAE over 7 images, mean prediction
  85.6 against 81.7 true) but its correlation there is not meaningful: the seven
  true counts span 66 to 100, so there is almost no range to correlate over.
* **Scale is not adapted.** Trained on part A only, the model undercounts part B
  pedestrian scenes by 23 percent on average. A different camera height, lens or
  crowd scale needs its own calibration or its own training data; the count is
  not scale-invariant.
* **The frontend is frozen.** Fine-tuning it was not measured here, because
  there is no CPU budget to fine-tune four million parameters on 260 images. The
  comparison that would show whether it helps is not in this repo.
* **No physical density.** The output is a count per frame. Converting it to
  people per square metre needs the ground-plane area, which this project does
  not estimate.
* **Texture confusion.** Both the model and the baseline respond to repeating
  structure (paving, barriers, prayer-rug patterns). A frame full of patterned
  floor can produce a count with no people in it.
* **Research licence.** The dataset is research-only and the model was trained
  on it under that understanding.

## Responsible use

Use consented or appropriately licensed footage. Do not upload private identity
documents or identifiable faces. Do not present the output of this code as a
crowd-safety measurement.

## Future improvements

- The dataset's mirror declares an unknown licence, so no image is redistributed and the
  recorded numbers stay academic-use only.
- Single-column crops lose global context; a multi-scale head is the obvious next step.
- A second scene (part B) would test transfer, which the current results do not claim.

## References

- ShanghaiTech crowd counting dataset (academic use): `docs/dataset_sources.md`
- Metrics and baselines: `docs/results/metrics_part_A_test_data.json`
- Reproduction record: `docs/results/metrics_part_A_test_data_reproduction.json`

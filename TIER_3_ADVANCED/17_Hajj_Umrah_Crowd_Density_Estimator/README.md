# 17. Hajj/Umrah Crowd Density Estimator

Estimates how many people are in a single still image of a crowd, and where they
are concentrated, using a convolutional density-map regressor. Each head
annotation is learned as a normalised Gaussian, the network predicts a
non-negative density field, and the estimated count is the integral of that
field.

Two estimators are included:

* `src/baseline.py` — the original classical edge-density proxy. It blurs a
  Canny edge map, colour-maps it and blends it over the photo. It is a texture
  measure, **not a people count**, and it is kept only as a labelled reference
  that the trained model is measured against.
* `src/model.py` — a small fully convolutional density-map regressor trained on
  ShanghaiTech part A, with real measured error on the official test split
  (see [Results](#results)).

## What this is not

This is a single-view visual density estimate. It does not track individuals,
it does not detect or identify anyone, it does not know the physical area of the
scene, and it was not trained or validated on Hajj or Umrah footage. It is not a
safety, evacuation, capacity-management or surveillance system. No operational
decision should rest on its output. See [Limitations](#limitations).

## Results

Measured on the official ShanghaiTech part A test split, 182 images the model
never saw during training or model selection. Mean ground-truth count 433.3.

| Estimator | MAE | RMSE | Pearson r | Mean bias | Mean predicted | Relative MAE |
|---|---|---|---|---|---|---|
| Density-map model | 254.6 | 370.0 | 0.189 | -86.8 | 346.5 | 0.59 |
| Edge-density baseline, calibrated | 302.3 | 366.2 | 0.207 | 117.7 | 551.0 | 0.70 |
| Constant prediction (training mean) | 303.7 | 369.6 | n/a | 108.1 | 541.4 | 0.70 |

Errors are in people. MAE is the mean absolute error of the count, RMSE the root
mean squared error, r the Pearson correlation between predicted and true counts,
relative MAE the MAE divided by the mean true count. The constant predictor is a
reference point: it shows how much of the baseline's apparent accuracy is just
the prior, with no image information at all.

The aggregate number hides the part that matters. Split by ground-truth density:

| Ground-truth band | Images | Model MAE | Model r | Baseline MAE | Constant MAE | Model mean prediction | True mean |
|---|---|---|---|---|---|---|---|
| low (<100) | 7 | 225.9 | 0.419 | 447.0 | 459.7 | 273.5 | 81.7 |
| medium (100-500) | 129 | 163.0 | 0.050 | 270.3 | 264.7 | 327.0 | 276.6 |
| high (500 or more) | 46 | 515.8 | -0.108 | 370.3 | 389.2 | 412.3 | 926.2 |

What these numbers say, without softening:

* The model is better than the baseline and better than a constant overall, by
  16 percent of MAE, and it is much better on the medium band.
* It fails on dense scenes. In the high band it undercounts by 55 percent on
  average, its correlation with the true count is slightly negative, and it is
  worse than the calibrated baseline there. The baseline "wins" that band only
  because it always predicts around 550, which is closer to the high-band mean
  than the model's 412 is.
* It over-predicts sparse scenes by more than three times (273 predicted against
  82 true). Predictions are compressed toward 300 to 450 across the whole range,
  which is why the correlation is low.
* Trained on part A and applied unchanged to part B (316 pedestrian-street
  images, mean count 124), the same model predicts 542 on average, MAE 418.9,
  r = -0.169. It does not transfer across the two scene types. No scale
  adaptation was implemented.

Figures in `docs/results/`:

* `scatter_pred_vs_true_part_A_test_data.png` — predicted against true count for
  the model and the calibrated baseline.
* `error_by_density_band_part_A_test_data.png` — MAE per density band, both
  estimators.
* The per-image example composites are generated locally by the evaluation
  script and are deliberately not committed: they are built from ShanghaiTech
  test photographs, and republishing dataset imagery would breach the terms
  described under Licence position below. Run the evaluation to regenerate them.
* `predictions_part_A_test_data.csv` — per-image predictions, errors and baseline
  scores.
* `metrics_part_A_test_data.json` — every number in this section, machine
  readable.
* `training_log_part_A.json` — loss and validation history.

### Hardware and time

Training and evaluation ran on 1 vCPU (Intel Xeon Platinum 8375C, 2.90 GHz) with
1.95 GB of RAM, CPU only, Python 3.10.12 and torch 2.14.1+cpu. No GPU was
available or used.

| Step | Setting | Time |
|---|---|---|
| Training | 8,000 steps, batch 4, 256x256 crops | 2,503 s total (about 0.31 s per step) |
| Test evaluation | 182 images, whole-image inference | 51.8 s (0.285 s per image) |

The 8,000 steps correspond to 32,000 sampled crops, about 123 passes over the
260 training images. Training was run in four segments because the machine
paused between them; each segment resumed from the saved optimizer snapshot with
the same seed and the same schedule, so the result is the same as one continuous
run of 8,000 steps.

Validation crop-count MAE on the 40 held-out training images moved between 57
and 146 over the run, with no clean downward trend after step 3,000, and ended at
70.2 against 86.3 for predicting zero. That flatness is the honest summary of
this model: it learned a weak, compressed estimator and stopped improving. It is
far from published results for much larger networks on this benchmark, which
report MAE around 70 on part A with a GPU and hundreds of epochs.

### Commands that produced these numbers

```bash
python scripts/fetch_dataset.py

python src/train.py --data-root data/input --part part_A --out models \
    --width 16 --crop 256 --steps 8000 --lr 3e-3 --sigma 12 --seed 0 \
    --val-images 40 --val-every 500 --log-every 200 --save-every 200 \
    --resume models/snapshot_part_A.pt

python src/evaluate.py --data-root data/input --part part_A \
    --checkpoint models/densitynet_part_A.pt --out docs/results \
    --extra-part part_B
```

The `--resume` flag continues from the last snapshot; omit it for a fresh run.
`--steps` is the total step count, so a resumed run keeps the same schedule.
Training writes the checkpoint and its snapshots into `models/`, which is
gitignored, so the evaluation command reads the file that training produced.


## Method

Detailed reasoning is in [`docs/methodology.md`](docs/methodology.md); the short
version:

1. Ground truth is a set of head-centre points per image.
2. Points are rendered as normalised Gaussians (12 px sigma, which is 3 cells at
   the stride-4 output grid) so a target map integrates to the number of
   annotated people.
3. A fully convolutional network (30,689 parameters, GroupNorm, linear head,
   output stride 4) is trained with Adam on 256×256 random crops. The loss is
   L1 distance on the density map plus L1 distance on the integrated count, both
   normalised by the target count.
4. The whole image is passed through the network at inference and the predicted
   density map is integrated to a count.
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

PyTorch is used on CPU only. The install command in `requirements.txt` pulls the
default PyTorch build; on a CPU-only machine the CPU wheel is smaller:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Reproduce

All commands run from this project directory.

```bash
# 1. fetch the data (not committed)
python scripts/fetch_dataset.py

# 2. train the density model on part A
python src/train.py --data-root data/input --part part_A --out models \
    --width 24 --crop 256 --steps 700 --lr 2e-3 --sigma 4 --seed 0 \
    --val-images 40 --val-every 175 --log-every 50

# 3. evaluate on the official part A test split, with the baseline for comparison
python src/evaluate.py --data-root data/input --part part_A \
    --checkpoint models/densitynet_part_A.pt --out docs/results

# 4. estimate the count for a single image
python src/main.py path/to/image.jpg --model models/densitynet_part_A.pt
```

`src/main.py` without `--model` runs only the edge-density baseline and prints
the proxy score with its warning.

## Tests

```bash
python -m pytest -q
```

The suite covers density-map rendering from known points, integration of a
density map to a count, model save/load round-trip, empty crowds, unreadable
images, the baseline on synthetic images and the metric functions. It does not
need the dataset.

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
docs/results/      measured metrics, predictions CSV, figures, checkpoint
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
  reliable where crowds are densest, which is exactly the regime a safety use
  case would care about most.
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

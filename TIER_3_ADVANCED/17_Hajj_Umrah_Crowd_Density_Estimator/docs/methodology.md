# Methodology — Hajj/Umrah Crowd Density Estimator

## 1. Problem statement

Given one still image of a crowd, estimate how many people are in the frame and
where the density is concentrated. The output is a density map: a non-negative
field over the image whose integral is the estimated count. This is a
single-view, single-frame visual estimate. It does not track people, does not
work across time by itself, and does not know the physical area of the scene, so
it cannot report people per square metre without an additional calibration step
that this project does not implement.

## 2. Approach chosen: density-map regression

Two families of method were considered.

**Head detection.** Train a detector for heads and count boxes. This gives
individual locations and identities across frames, but in the crowds this
project targets, heads overlap heavily; box annotations are expensive and the
dataset used here (ShanghaiTech) provides point annotations, not boxes. A
detector trained on points-derived boxes would inherit the annotation noise, and
in the densest regions it would miss precisely the people that matter most.

**Density-map regression.** A convolutional network maps the image to a
non-negative density field, trained against a density field rendered from the
point annotations. The count is the integral of the prediction. This copes with
heavy occlusion because the target is a smoothed field rather than an
instance-level decision, it uses the point annotations as they are shipped, and
it produces a spatial map for free. The weakness is that individual people are
not resolved and the field is only as sharp as the model learns to make it.

Density-map regression was chosen. The classical edge-density proxy that shipped
with the project is kept alongside it as a labelled baseline, not as a
deliverable in its own right.

## 3. Data

ShanghaiTech (Zhang et al., CVPR 2016), obtained through a public Kaggle mirror
by `scripts/fetch_dataset.py`. Two parts:

| Part | Scene type | Train | Test | Ground-truth counts |
|---|---|---|---|---|
| A | Internet images of dense crowds | 300 | 182 | 33–3138, median 378 |
| B | Pedestrian streets, sparser | 400 | 316 | 9–576, median 99 |

Annotations are point coordinates in `image_info.location` of each `.mat` file.

Licence: ShanghaiTech is distributed for academic research use. The Kaggle
mirror declares its licence as "Unknown". The dataset is therefore treated as
research-only, is never committed to the repository, and the numbers reported
here are research-protocol numbers on that dataset, not a cleared commercial
result.

Splits: the official part A / part B train/test split is used as shipped. From
the official training split, 40 images are held out by a fixed seed (`seed=0`)
for model selection and for the training-side calibration of the baseline. The
official test split is never used for training, model selection or calibration.

## 4. Target construction

Each head annotation is rendered as a normalised Gaussian, so one point
integrates to exactly 1.0 and a map integrates to the number of people.

* The network predicts at output stride 4, so the target is built directly on
  the stride-4 grid: point coordinates divided by 4 and a Gaussian sigma of
  12/4 = 3 grid cells, equivalent to a sigma of 12 pixels at full resolution
  followed by a 4×4 block sum. A 12 px sigma was used after a 4 px sigma failed
  to learn anything measurable in the available step budget: it makes the target
  a smoother field, which a small network can fit faster, at the cost of a less
  sharply localised heat map.
* The target for a crop therefore integrates to the number of annotated heads
  inside that crop. Heads cut by the crop boundary lose the mass outside the
  crop; this is expected and is why crop-level counts are slightly lower than
  full-image counts.
* At inference the whole image is passed through the network in one forward
  pass, which avoids the seams and double counting that tiled inference
  introduces.

## 5. Model

`src/model.py`, `DensityNet`: a fully convolutional network, output stride 4,
GroupNorm instead of BatchNorm so behaviour does not depend on batch size, and a
linear output head. The head is linear rather than ReLU because a rectified head
can settle at exactly zero output, where its gradient vanishes and the network
never recovers; that failure was observed during development. Non-negativity is
enforced when the map is read out, not inside the network.

* Width 16, 30,689 parameters.
* Receptive field is small by design: the model is meant to run on a CPU.

## 6. Training

* Random 256×256 crops, horizontal flip with probability 0.5.
* Batch size 4, Adam, learning rate 3e-3 with cosine decay to zero over the
  total step count of 8,000.
* Fixed step budget rather than an epoch count, because the budget is CPU time.
  Crop positions, image order and flips are drawn once from `seed=0`, so the run
  is reproducible on the same machine.
* Loss, per image, both terms normalised by the target count so that a crop with
  five people is weighted like a crop with five hundred:

  ```
  L = |pred_density - target_density|_1 / (count + 1)
      + 0.5 * |pred_count - target_count| / (count + 1)
  ```

* Gradient clipping at norm 1.0.

## 7. Evaluation protocol

* Metrics: mean absolute error and root mean squared error of the predicted
  count, Pearson correlation between predicted and true counts, and mean bias.
* Error is reported separately in three ground-truth density bands,
  <100, 100–500 and ≥500 people, because an aggregate number hides the
  high-density failure mode that matters for this use case.
* The baseline is scored on the same images. Because its score is a texture
  measure and not a count, a least-squares linear map from score to count is
  fitted on the training split and applied unchanged to the test split.
* Model selection uses crop-level count MAE on the 40 held-out training images.
  Full-image test evaluation happens once, after training.

## 8. Failure modes to look for

* Systematic undercounting in the densest images, where heads overlap and the
  network cannot separate them.
* Over-reaction to repeating texture (prayer-rug patterns, paving, barriers),
  which is the same failure the edge-density baseline has.
* Perspective: a fixed image scale means apparent head size changes with
  distance; a scene with a strong ground plane will be counted less accurately
  than a near-orthographic elevated view.
* Domain shift: nothing here was trained or validated on Hajj or Umrah footage.

## 9. Experiment log

Runs that shaped the final model. All on ShanghaiTech part A, CPU only.
"Val crop MAE" is count MAE on 40 held-out training crops, not a test number.

| Run | Change | Steps | Val crop MAE | Outcome |
|---|---|---|---|---|
| 1 | width 16, stride 4, sigma 4 px, ReLU head, lr 1e-3 | 400 | 86.26 | Output collapsed to exactly zero and never moved: the rectified head sat at the point where its gradient vanishes. |
| 2 | linear head, sigma 4 px | 200 | 78.6 | Learning started but stayed weak. |
| 3 | width 24, sigma 4 px | 700 | 83.3 | Still close to the zero-prediction baseline of 86.3. |
| 4 | width 16, sigma 12 px, lr 3e-3, near-empty head init | 350 | 76.9 | Faster learning with a smoother target. |
| 5 | as run 4, longer | 3,000 | 72.1 | Test MAE 254.8, r 0.188, high band MAE 521.4. |
| 6 | as run 5, resumed to 8,000 steps | 8,000 | 70.2 | Test MAE 254.6, r 0.189. Doubling the steps did not move the test numbers, so the limit is the model and the data budget, not the step count. |
| 7 | stride 8 (three pooling stages, larger receptive field) | 600 | 84.4 | Abandoned: no gain at the step budget available, so the stride-4 model was kept. |

The final model is run 6. Its figures and metrics are in `docs/results/`; the
README carries the full test tables and the failure analysis.

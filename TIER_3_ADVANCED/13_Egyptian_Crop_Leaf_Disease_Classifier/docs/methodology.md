# Methodology — Egyptian Crop Leaf-Disease Classifier

## Pipeline

1. **Acquire.** `src/fetch_data.py` downloads the PlantVillage mirror over the public Kaggle HTTP API, indexes the archive without unpacking it, and extracts only the files named in the split manifest. Both the `color` and the matching `segmented` renderings are extracted, because the background experiments need the leaf mask. PlantVillage is licensed CC BY-SA 3.0 by its authors: the dataset card shipped in `spMohanty/PlantVillage-Dataset` (`README_HF.md`) and republished at <https://huggingface.co/datasets/mohanty/PlantVillage> declares `license: cc-by-sa-3.0`. The README's licence table carries the attribution and the figure derived from it.
2. **Split once, store it.** `src/splits.py` builds a stratified train / validation / test split, seeded per class, and writes it to `data/raw/split_manifest.csv`. Every later stage reads that file. The split is disjoint by construction and verified by `splits.verify_split`.
3. **Describe.** `src/features.py` computes a 312-value descriptor: an HSV histogram with 16 bins per channel, a 256-bin local-binary-pattern histogram, and eight summary statistics. `extract_features` accepts a boolean region mask, which is how leaf-only and background-only descriptors are produced.
4. **Baseline.** `src/classical.py` standardises the descriptors and fits k-nearest neighbours (k=5, distance weighted) and multinomial logistic regression.
5. **Transfer learning.** `src/cnn.py` fine-tunes MobileNetV3-Small. The classifier head is trained alone for one epoch with the backbone frozen, then the whole network is trained at a lower learning rate. Training and validation transforms differ; the validation transform is a deterministic resize and centre crop. The epoch with the best validation macro F1 is kept.
6. **Evaluate once.** `src/metrics.py` computes every number from a single confusion matrix, so the summary table, the per-class table and the plotted figure cannot disagree.
7. **Stress.** `src/stress.py` renders two variants of the test split: a lighting-only change, and a leaf-on-a-different-backdrop composite.

## Preprocessing

* Training augmentation: random resized crop (scale 0.65 to 1.0), horizontal and vertical flip, colour jitter on brightness, contrast, saturation and hue.
* Evaluation: resize to 256, centre crop to 224, ImageNet normalisation. No randomness at evaluation time.
* The classical descriptor is computed on the full-resolution image, not on the 224 crop, so it is not affected by the CNN's augmentation pipeline.

## Experiment log

| Run | Dataset/version | Parameters | Metric | Notes |
|---|---|---|---|---|
| 1 | PlantVillage mirror `abdallahalidev/plantvillage-dataset`, 38 classes, 54,305 colour images, 256x256 | split seed 42; train 100/class (3,800), val 40/class (1,503), test 80/class (2,838) | kNN (k=5) on colour/texture | test accuracy 0.6892, macro F1 0.6867 |
| 2 | same | same | logistic regression on colour/texture | test accuracy 0.8048, macro F1 0.8028 |
| 3 | same | MobileNetV3-Small, batch 8, head 1 epoch at 1e-3 then 3 epochs at 3e-4, AdamW, cosine per epoch, 337.6 s on 1 CPU | CNN clean test | accuracy 0.9232, macro F1 0.9223; best epoch 4 of 4 |
| 4 | same test split, lighting stress | as run 3 | CNN / logistic / kNN | 0.8968 / 0.4951 / 0.4619 |
| 5 | same test split, background swap | as run 3 | CNN / logistic / kNN | 0.7665 / 0.1461 / 0.1084 |
| 6 | leaf-only and background-only descriptors, logistic regression | 40/class train, full test split | region probe | leaf 0.7009, background 0.4689, chance 0.0263 |

## Failure cases and what the numbers mean

The confusion matrices in `docs/results/` show most of the remaining error between visually similar conditions on the same crop: the two maize leaf-spot classes, and the tomato blight and spot classes. The region probes show the larger problem: a classifier that never sees a leaf pixel still reaches 46.9 percent accuracy, because PlantVillage classes were photographed in separate sessions and the backdrop identifies the session. Replacing the backdrop costs the CNN 15.7 accuracy points. Results are reported on this basis rather than as a claim of field performance.

## Reproducing

```bash
python -m src.fetch_data --out data/raw
python -m src.main run --raw data/raw --work data/output --results docs/results
python -m pytest tests -q
```

The manifest, the training configuration and the full metric payload are stored under `data/raw/`, `data/output/cnn/training_history.json` and `docs/results/metrics.json`.

# Dataset sources: Project 13 (Crop Leaf Disease Classifier)

## 1. PlantVillage (the 38-class benchmark)

- **Name:** PlantVillage dataset.
- **Official sources:** https://github.com/spMohanty/PlantVillage-Dataset and https://huggingface.co/datasets/mohanty/PlantVillage.
- **Licence:** CC BY-SA 3.0, the licence the dataset's authors declare on the card shipped with it
  (`README_HF.md` in `spMohanty/PlantVillage-Dataset`, and the same card on the Hugging Face Hub).
  The Kaggle mirror this project downloads from, `abdallahalidev/plantvillage-dataset`, states
  **CC BY-NC-SA 4.0** in its own metadata. The two are not the same grant: the mirror adds a
  non-commercial restriction and moves to the 4.0 text. Both permit the use made here, which is
  non-commercial research and a portfolio, so this project takes the stricter of the two: attribution,
  share-alike and no commercial use. Anyone reusing these figures commercially must go to the
  authors' own distribution rather than the mirror.
- **Size:** 8,141 images in the colour subset used here, 38 crop-disease classes.
- **Why it fits:** expert-labelled leaf images with a controlled background, which makes it a clean classification benchmark.
- **Fetch:** `python -m src.fetch_data`.
- **Limitations:** controlled studio backgrounds, so accuracy does not transfer to field photographs. A split audit found 8,141 unique average hashes and one near-duplicate pair crossing train and validation, none touching test.
- **Committed data:** none.

## 2. EgyPLI (the Egyptian field benchmark)

- **Name:** EgyPLI, the Egyptian Plant Leaf Image dataset.
- **Official sources:** dataset https://doi.org/10.34740/kaggle/dsv/9782525 (Kaggle `mahmoudshaheen1134/plant-leaf-image-dataset`); data descriptor https://doi.org/10.1038/s41597-025-06539-8 (Sarhan and Shaheen, Scientific Data).
- **Licence:** CC BY 4.0.
- **Size:** 3,588 images, all 256x256 RGB, verified by walking the extracted archive.
- **Classes:** eight species folders: Apple 519, Berry 340, Fig 508, Guava 520, Orange 547, Palm 468, Persimmon 527, Tomato 159.
- **Fetch:** `curl -sL -o egypli.zip https://www.kaggle.com/api/v1/datasets/download/mahmoudshaheen1134/plant-leaf-image-dataset` (302 redirect, no credentials), then unzip.
- **Verified gaps:** no per-image health label, no plant or capture identifier, and the eighth folder ships as `Palm` while the paper lists `Plum`. The health task is not run and no label is invented.
- **Groups:** derived per species and capture minute from the filename timestamp: 126 groups over 4 capture days. Documented as a derivation, not an author annotation.
- **Measured:** MobileNetV3-Small, six epochs, seed 42, held-out test of 581 images: accuracy 0.9208, macro F1 0.9125. This is a repository measurement, not the paper's score.
- **Committed data:** none; the manifest and metrics are committed under `docs/results/`.

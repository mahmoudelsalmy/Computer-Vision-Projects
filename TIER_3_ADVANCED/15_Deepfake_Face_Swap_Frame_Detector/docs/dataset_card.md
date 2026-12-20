# Dataset card

## Base imagery

| Field | Value |
|---|---|
| Name | UTKFace (aligned and cropped face chips) |
| Reference | Zhang, Song, Qi and Liu, "Age Progression / Regression by Conditional Adversarial Autoencoder", CVPR 2017 |
| Distribution used | Kaggle public dataset `jangedoo/utkface-new`, unauthenticated HTTP download |
| Form | 200x200 JPEG face chips produced by a dlib face-chip extractor |
| Terms | No open licence. The dataset's own repository (`https://github.com/aicip/UTKFace`) has no `LICENSE` file, and its README section "License Claim" states: "The UTKFace dataset is avaiable for non-commercial research purposes only", that the images were collected from the Internet and are "not property of AICIP", and that "the copyright belongs to the original owners". That is a permission for non-commercial research, not a licence that grants redistribution or commercial use. The Kaggle mirror `jangedoo/utkface-new` records "Data files (c) Original Authors", which says the same thing: copyright in the images stays with their original owners. |
| Redistribution | Not redistributed. No image from this dataset is committed to this repository. `data/` is ignored. |
| Attribution | UTKFace is cited in the project README and in `src/build_dataset.py`. |

The dataset is used here only to obtain face texture for a research
experiment. Nothing in this repository reproduces, resells or republishes the
images, and the trained weights are not a face-recognition or identity model.

## Benchmarks deliberately not used

FaceForensics++ and Celeb-DF both require a signed request and manual approval
before download. They were not requested and are not used. Unlicensed
re-uploads of either dataset were not used. This means the detector has **not**
been validated against real deepfakes, which is stated in the README
limitations section.

## Generated manipulation set

Built by `src/build_dataset.py` with seed 2024.

| Split | Base identities | Frames per base | Samples |
|---|---|---|---|
| train | 612 | 5 | 6,120 (3,060 real, 3,060 manipulated) |
| val | 144 | 5 | 1,440 (720 / 720) |
| test | 144 | 5 | 1,440 per family (720 / 720) |
| videos | 24 | 16 | 96 videos |

Families: `swap_alpha` (trained on), `swap_seamless` (held out),
`recompress` (held out), `control` (both classes unmanipulated).

Splits are over base identities. A face used in training never appears in
validation or test, and a manipulation donor face is always drawn from the same
split as its target.

## Positive and negative controls

- Real and manipulated samples are generated from the same base image with the
  same finalisation pipeline (border extension, crop, photometric jitter, one
  JPEG pass from a shared quality range). Compression history is therefore not
  a shortcut cue.
- The `control` family labels a second unmanipulated frame as "manipulated". A
  detector with no spurious signal scores about 0.5 AUC on it; the measured
  value is 0.497.

## Known biases

- 900 identities is small, and UTKFace's demographic composition is not
  representative.
- The chips are tightly cropped and aligned, so the detector never sees the
  wide framing of a real video frame during training. The evaluation videos
  apply the same framing, so this is a controlled but narrow setting.
- All manipulations are synthetic composites produced by the code in this
  repository. They are not a sample of real deepfake generators.

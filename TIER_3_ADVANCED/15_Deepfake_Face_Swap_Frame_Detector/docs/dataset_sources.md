# Dataset sources: Project 15 (Deepfake Frame Detector)

## Status: available for research use, not redistributable

- **Name:** UTKFace (aligned and cropped face chips).
- **Official source:** the UTKFace release referenced in `docs/dataset_card.md`.
- **Licence:** UTKFace carries no open licence. Its own repository states, under "License Claim", that the dataset is available for non-commercial research use only. The exact wording is quoted in `docs/dataset_card.md`.
- **How to get it:** one unauthenticated request, no account and no click-through:
  `curl -L -o utkface.zip https://www.kaggle.com/api/v1/datasets/download/jangedoo/utkface-new`
  (347 MB, 66,976 200x200 chips). Unzip and pass the chip directory to
  `python -m src.build_dataset --source-dir <chips>`.
- **Use here:** non-commercial research and portfolio use, which is the use the dataset's own
  terms permit and the use this repository makes. The owner of this repository accepted those
  terms on 23 Dec 2026 on that basis.
- **Consequence:** the pipeline runs end to end from the public mirror. The images are still
  never committed and no crop of a face appears in the repository or its figures.
- **What is not used:** unlicensed re-uploads of UTKFace or of the FaceForensics family are not used either, and that decision is recorded in the README.
- **Manipulation data:** generated locally from face chips by `python -m src.build_dataset --source-dir /path/to/UTKFace --out data/generated`. Nothing generated from third-party faces is committed.

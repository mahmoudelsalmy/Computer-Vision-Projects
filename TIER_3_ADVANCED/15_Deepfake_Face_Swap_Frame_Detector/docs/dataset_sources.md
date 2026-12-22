# Dataset sources: Project 15 (Deepfake Frame Detector)

## Status: blocked on the source dataset's terms

- **Name:** UTKFace (aligned and cropped face chips).
- **Official source:** the UTKFace release referenced in `docs/dataset_card.md`.
- **Licence:** UTKFace carries no open licence. Its own repository states, under "License Claim", that the dataset is available for non-commercial research use only. The exact wording is quoted in `docs/dataset_card.md`.
- **Consequence:** the project's documented build step needs `--source-dir` pointing at UTKFace chips, and those chips cannot be fetched or committed here. The project therefore does not run end to end, its suite passes, and its README says it is not counted as working.
- **What is not used:** unlicensed re-uploads of UTKFace or of the FaceForensics family are not used either, and that decision is recorded in the README.
- **Manipulation data:** generated locally from face chips by `python -m src.build_dataset --source-dir /path/to/UTKFace --out data/generated`. Nothing generated from third-party faces is committed.

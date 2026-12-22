# Dataset sources: Project 17 (Crowd Density Estimator)

## Real dataset

- **Name:** ShanghaiTech crowd counting dataset (part A and part B).
- **Official source:** the original ShanghaiTech release; this project fetches a public Kaggle mirror through the plain HTTP API.
- **Licence:** the dataset is released for academic research use; the mirror declares its licence as unknown. Images and annotations must not be redistributed and are never committed.
- **Size:** the fetch reported part B at 400 training and 316 test images; part A is fetched by the same script and its counts are printed by the run.
- **Annotations:** per-head point annotations, converted to density maps by the training code.
- **Why it fits:** dense real crowds, which is the Hajj and Umrah scenario the project targets.
- **Fetch:** `python scripts/fetch_dataset.py` (verifies a SHA-256 and prints the licence note).
- **Limitations:** the documented run is 1,500 steps; the verification pass ran 20 steps as a smoke test only, so no accuracy claim is made from it. The mirror's licence position is stated in the README.
- **Committed data:** none.

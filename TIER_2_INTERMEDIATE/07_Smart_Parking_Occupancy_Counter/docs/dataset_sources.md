# Dataset sources: Project 07 (Smart Parking Occupancy)

## Real dataset

- **Name:** PKLot parking-lot database.
- **Official source:** https://web.inf.ufpr.br/vri/databases/parking-lot-database/ (mirror used by the script: https://huggingface.co/datasets/dronefreak/PKLot).
- **Licence:** as stated by the dataset's own page; the repository does not redistribute any image.
- **Size:** the script downloads one sequence (UFPR05) and uses 12 frames covering 40 bays.
- **Classes:** per-bay occupancy (occupied / free), with per-bay regions of interest derived by the prepare script.
- **Why it fits:** fixed cameras over real car parks under different weather and lighting, which is the deployment case for a parking counter.
- **Fetch:** `python scripts/fetch_pklot.py` (about 102 s), then `python scripts/prepare_pklot.py`.
- **Measured:** 3,668 of 3,680 bay-frames labelled (99.7 %), 67.7 % occupied; evaluation accuracy 0.9699 raw, 0.9671 smoothed, balanced accuracy 0.7756.
- **Limitations:** one sequence and 40 bays; the balanced accuracy shows the class imbalance is not fully handled.
- **Committed data:** none.

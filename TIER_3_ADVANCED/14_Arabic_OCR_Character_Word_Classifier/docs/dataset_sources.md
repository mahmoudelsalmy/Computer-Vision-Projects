# Dataset sources: Project 14 (Arabic OCR)

## Real dataset

- **Name:** AHCD, Arabic Handwritten Characters Dataset.
- **Official source:** https://www.kaggle.com/datasets/mloey1/ahcd1.
- **Licence:** ODbL 1.0 for the database with DbCL 1.0 for the contents, as recorded on the Kaggle listing.
- **Size:** 13,440 training images and 3,360 test images, all 32x32 greyscale PNGs (verified by extraction).
- **Classes:** 28 Arabic letters, 480 training and 120 test images per class.
- **Why it fits:** isolated handwritten characters in the exact script the project targets, with a standard split.
- **Fetch:** `python scripts/fetch_ahcd.py` (24 MB archive, no credentials).
- **Limitations:** isolated characters only; no words, no diacritics, no real document layouts. One epoch on CPU reaches validation accuracy 0.6674 in about 25 s; the documented run is ten epochs.
- **Committed data:** none.

# Dataset sources: Project 16 (Cairo Junction Vehicle Counter)

## Real dataset

- **Name:** BMD-45, a real traffic-camera junction dataset.
- **Official source:** https://huggingface.co/datasets/weizhiweide1/BMD-45.
- **Licence:** CC BY 4.0.
- **Size:** the script downloads 48 frames from the BMD-45 validation split, plus annotations.
- **Classes / annotations:** per-vehicle bounding boxes with crossing times, reconstructed into clips by `scripts/build_clips.py`.
- **Why it fits:** a real junction camera with real traffic, which is what a Cairo counting pipeline has to handle.
- **Fetch:** `python scripts/fetch_bmd45.py --frames 48`, then `python scripts/build_clips.py`.
- **Measured:** 75 annotated crossings; baseline precision 0.952 and recall 0.787, improved variant 0.925 and 0.827.
- **Limitations:** 48 frames is a subset; crossing counts depend on the reconstructed clips.
- **Committed data:** none.

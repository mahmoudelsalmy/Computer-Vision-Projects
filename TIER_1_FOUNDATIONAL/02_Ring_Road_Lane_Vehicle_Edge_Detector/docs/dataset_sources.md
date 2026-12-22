# Dataset sources: Project 02 (Lane and Vehicle Edge Detector)

## Real dataset

- **Name:** KITTI Vision Benchmark Suite, road/lane and object detection frames.
- **Official source:** https://www.cvlibs.net/datasets/kitti/ (account and licence click-through).
- **Licence:** as stated on the KITTI benchmark site; the repository never redistributes frames.
- **Use here:** 120 KITTI training frames, disjoint from the frames the detector is evaluated on.
- **Measured:** real-road vehicle recall is 0.076 on the KITTI frames. That is the project's weakest number and the README states it rather than hiding it.

## Synthetic benchmark and sample

- **Name:** the project's own renderer (`scripts/benchmark.py`, `scripts/benchmark_vehicles.py`) with exact ground truth for lanes and vehicles.
- **Why it exists:** KITTI needs an account, so the documented command has to run without it. A 60-frame 640x360 clip is rendered by `scripts/make_sample_clip.py` and committed at `data/input/clip.mp4` (2 MB), so `python src/main.py data/input/clip.mp4` works on a fresh clone.
- **Labelling:** the clip is labelled synthetic in the README next to the command it serves. No synthetic number is presented as a road measurement.
- **Threshold protocol:** the vehicle operating point is selected on a dev seed and reported on a disjoint test seed (`docs/results/vehicle_threshold_protocol.json`).
- **Committed data:** the 2 MB sample clip only.

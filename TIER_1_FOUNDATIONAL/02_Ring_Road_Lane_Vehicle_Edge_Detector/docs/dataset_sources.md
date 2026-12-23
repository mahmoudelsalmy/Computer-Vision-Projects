# Dataset sources: Project 02 (Lane and Vehicle Edge Detector)

## Real dataset

- **Name:** KITTI Vision Benchmark Suite, road/lane and object detection frames.
- **Official source:** https://www.cvlibs.net/datasets/kitti/. The benchmark site offers a
  registration form, but the archives themselves are served without any account from KITTI's own
  bucket: `s3.eu-central-1.amazonaws.com/avg-kitti/data_road.zip` (449 MB, 289 road training
  frames with `image_2` and `gt_image_2`), `data_object_label_2.zip` (5.6 MB, 7,481 label files)
  and `data_object_image_2.zip` (12 GB, the object frames). No login, no click-through.
- **Fetching a few frames from the 12 GB archive:** read the zip's central directory and range-read
  only the entries the committed frame lists name, rather than downloading the archive. That is how
  the 240 frames used below were obtained.
- **Licence:** CC BY-NC-SA 3.0, which permits non-commercial use with attribution and share-alike for
  derived work. This repository is a non-commercial student portfolio, which is the use the licence
  covers; the repository owner accepted those terms on 23 Dec 2026 on that basis. Nothing from the
  dataset is redistributed: no frame is committed, only frame lists, measurements and derived
  overlays.
- **Use here:** 120 KITTI training frames, disjoint from the frames the detector is evaluated on.
- **Measured:** real-road vehicle recall is 0.076 on the KITTI frames. That is the project's weakest number and the README states it rather than hiding it.

## Synthetic benchmark and sample

- **Name:** the project's own renderer (`scripts/benchmark.py`, `scripts/benchmark_vehicles.py`) with exact ground truth for lanes and vehicles.
- **Why it exists:** KITTI needs an account, so the documented command has to run without it. A 60-frame 640x360 clip is rendered by `scripts/make_sample_clip.py` and committed at `data/input/clip.mp4` (2 MB), so `python src/main.py data/input/clip.mp4` works on a fresh clone.
- **Labelling:** the clip is labelled synthetic in the README next to the command it serves. No synthetic number is presented as a road measurement.
- **Threshold protocol:** the vehicle operating point is selected on a dev seed and reported on a disjoint test seed (`docs/results/vehicle_threshold_protocol.json`).
- **Committed data:** the 2 MB sample clip only.

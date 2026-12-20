# Data sources, licences and what is committed

## Synthetic scenes

The lane and vehicle benchmarks render their own scenes from a seeded random
generator (`scripts/benchmark.py`, `scripts/benchmark_vehicles.py`). There is no
dataset to download and no licence to observe for the scenes themselves. The
rendered example frames under `docs/results/` are outputs of this repository's own
code.

## KITTI

The real-footage evaluation uses the KITTI Vision Benchmark Suite:

- **Object detection**: `data_object_image_2.zip` (left colour images) and
  `data_object_label_2.zip` (2D and 3D labels), from
  `https://s3.eu-central-1.amazonaws.com/avg-kitti/`, described at
  `https://www.cvlibs.net/datasets/kitti/eval_object.php`.
- **Road**: `data_road.zip` (images, ego-lane and road masks, calibration), from
  the same bucket, described at `https://www.cvlibs.net/datasets/kitti/eval_road.php`.

**Licence as stated by the source: Creative Commons
Attribution-NonCommercial-ShareAlike 3.0 (CC BY-NC-SA 3.0).** Use here is
non-commercial, for evaluation and education. Attribution: KITTI Vision Benchmark
Suite, Karlsruhe Institute of Technology and the Toyota Technological Institute at
Chicago (A. Geiger, P. Lenz, C. Stiller, R. Urtasun).

### What is used

- 90 object-detection training frames (`000001`-`000193`), split into three
  disjoint lists:
  - `docs/results/kitti/vehicle_frames.txt`: 70 frames used for the reported
    precision/recall numbers;
  - `docs/results/kitti/vehicle_empty_frames.txt`: 20 frames with no vehicle label
    at all, used for the false-positive rate;
  - `docs/results/kitti/vehicle_dev_frames.txt`: 30 frames used only to choose the
    road-plane tolerance (10%) before the reported run. No reported number comes
    from these frames.
- 73 KITTI Road training images, of which the 24 `um_*` sequences also ship an
  ego-lane mask. Only those 24 enter the lane measurement; the others carry a road
  mask only.

### What is committed

- The three frame lists above, which are identifiers only.
- `docs/results/kitti_road_report.json`, the measured results.
- Six derived overlay figures in `docs/results/kitti/`, which are annotated
  versions of KITTI frames. Under the ShareAlike term they are redistributed under
  the same CC BY-NC-SA 3.0 licence, with the attribution above.

### What is not committed

- The KITTI archives, the frame images and the label files. Download them from the
  URLs above into `data/input/kitti/` and point the evaluation script at them:

```
data/input/kitti/object/training/image_2/   # KITTI object images
data/input/kitti/object/training/label_2/   # KITTI object labels
data/input/kitti/road/training/image_2/     # KITTI Road images
data/input/kitti/road/training/gt_image_2/  # KITTI Road ego-lane masks
```

```bash
python scripts/evaluate_kitti_road.py --part both \
    --images-dir data/input/kitti/object/training/image_2 \
    --labels-dir data/input/kitti/object/training/label_2 \
    --road-dir data/input/kitti/road/training \
    --examples 3
```

The frame lists are committed precisely so the numbers can be re-derived from a
local download without redistributing the dataset itself.

## Private footage

`data/input/` and `data/output/` are meant for input footage and generated videos.
Dashcam footage can contain identifiable people, number plates and locations, so
nothing from those directories is committed.

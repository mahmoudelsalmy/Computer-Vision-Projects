# Dataset sources: Project 03 (Panorama Stitcher)

## Real dataset

- **Name:** HPatches (Balntas et al., CVPR 2017), viewpoint sequences.
- **Official source:** the HPatches repository (`hpatches-sequences-release.zip`) or its Hugging Face mirror.
- **Licence:** MIT.
- **Size:** 59 `v_*` sequences of six real photographs each; this project evaluates eight sequences, 48 photographs at 1380x914 px: `v_bricks`, `v_courses`, `v_graffiti`, `v_london`, `v_posters`, `v_underground`, `v_wall`, `v_yard`.
- **Ground truth:** the recorded homography `H_1_i` for each view.
- **Fetch:** manual download; `python scripts/evaluate_hpatches.py --data-root /path/to/hpatches-sequences-release`.
- **Limitations:** near-planar scenes only, so parallax is not exercised. Only the stitched output figures are committed, not the source photographs, because the MIT licence covers this repository's code and not the dataset authors' images.

## Synthetic scenes and committed sample

- **Name:** rendered scenes from `scripts/synthetic_scene.py`, with exact known geometry.
- **Committed sample:** three overlapping views of scene A (163 KB total) at `data/input/left.jpg`, `middle.jpg`, `right.jpg`, so the documented command runs on a fresh clone. They are rendered views, not photographs, and the README says so at the command.

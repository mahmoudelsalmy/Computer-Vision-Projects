# Dataset sources: Project 10 (Multi-Exposure HDR Fusion)

## Status: no external dataset; synthetic scenes with a camera model

- **Name:** the project's own scene and camera model (`src/hdr_fusion/synthetic.py`), which renders a bracket of exposures with known radiance and known clipping.
- **Why synthetic:** exact ground truth for radiance is what makes the fusion error measurable; no openly licensed bracketed-exposure dataset with per-frame radiance was found and used.
- **Committed inputs:** two scenes' input frames under `docs/results/scene1_inputs/` and `scene2_inputs/`, so the documented fuse command runs on a fresh clone.
- **Reproduce:** `python scripts/make_examples.py`, then `python src/main.py docs/results/scene1_inputs/input_*.jpg -o data/output/fused.jpg`.
- **Limitations:** the README says plainly that every number comes from synthetic scenes, and that a real camera bracket is the next step.
- **Test dependency:** `requirements.txt` declares pytest, so the suite installs on a fresh clone.

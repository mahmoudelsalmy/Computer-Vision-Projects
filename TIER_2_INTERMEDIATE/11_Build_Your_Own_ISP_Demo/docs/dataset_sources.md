# Dataset sources: Project 11 (Build Your Own ISP)

## Status: synthetic scene with known ground truth

- **Name:** the project's own synthetic scene and illuminant model (`src/synth.py`), which produces a raw mosaic whose ideal image is known.
- **Why synthetic:** every ISP stage can be compared against the ideal image, which a real raw file cannot provide.
- **Reproduce:** `python src/cli.py synthetic --out-dir data/output`.
- **Optional real input:** the README documents running the pipeline on a real RAW file from https://raw.pixls.us/, a library of camera raw samples where each file carries its own licence; nothing from it is committed.
- **Limitations:** the synthetic scene does not reproduce sensor noise, lens shading or demosaic artefacts of a real sensor.

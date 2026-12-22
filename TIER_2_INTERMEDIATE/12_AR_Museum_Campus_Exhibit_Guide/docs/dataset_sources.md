# Dataset sources: Project 12 (AR Museum and Campus Exhibit Guide)

## Marker images

- **Name:** AprilTag images, family 36h11.
- **Official source:** https://github.com/AprilRobotics/apriltag-imgs.
- **Licence:** BSD-2-Clause.
- **Why it fits:** printable fiducial markers with no licensing question, so the guide can be reproduced by anyone with a printer.

## Real photographs

- **Name:** five real photographs of markers, committed at `data/real_images/`.
- **Licence and provenance:** recorded in `data/real_images/NOTICE.md`.
- **Measured:** 3 of the 5 carry detectable markers, 36 markers in total (`python src/main.py detect data/real_images`).

## Synthetic calibration

- **Name:** 15 rendered chessboard views with exactly known intrinsics (`scripts/make_calibration_views.py`), used to check that the calibration routine recovers a known camera. The README states this does not replace calibrating a physical camera.
- **Committed data:** the five real photographs, the marker images used as samples, and the sample calibration JSON.

# Dataset sources: Project 05 (Bubble Sheet Grader)

## Real photographs

- **Name:** sample answer-sheet scans published in the OMRChecker project.
- **Official source:** https://github.com/Udayraj123/OMRChecker.
- **Licence:** the repository publishes one MIT licence for the whole project; it has no separate licence for the sample photographs, which are community-contributed scans of real answer sheets. That repository licence is the only grant the project relies on, and `evaluation/fetch_real_photos.py` records each file's origin and the base URL it is fetched from, and `evaluation/real_photo_labels.json` records the per-photograph verdicts.
- **Use here:** the real-photo verdicts are recorded per file in `evaluation/`.
- **Limitations:** answer sheets carry student names and identifiers, so nothing from them is committed. The README states the consent and privacy position.

## Synthetic sheets

- **Name:** the project's own template renderer (`python src/main.py render-template`), which produces sheets with known answers and known bubble geometry.
- **Why it exists:** it gives exact ground truth for grading accuracy without exposing anyone's answer sheet.
- **Committed data:** the rendered template only.

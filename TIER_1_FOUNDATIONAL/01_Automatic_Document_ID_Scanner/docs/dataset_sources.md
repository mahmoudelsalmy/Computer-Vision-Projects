# Dataset sources: Project 01 (Document ID Scanner)

## Real dataset

- **Name:** SmartDoc 2015 Challenge 1 dataset (video-based document capture on smartphones).
- **Official source:** https://github.com/jchazalon/smartdoc15-ch1-dataset (release v2.0.0).
- **Licence:** CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.
- **Attribution:** Burie, Chazalon, Coustaty, Eskenazi, Luqman, Mehri, Nayef, Ogier, Prum and Rusinol, SmartDoc 2015 Challenge 1 dataset, CC BY 4.0.
- **Size:** about 1.02 GB of archives; the repository selects 150 annotated frames (5 background classes, 30 frames each).
- **Classes:** background conditions (plain light table, cluttered desk, and others), plus per-frame page corner ground truth.
- **Why it fits:** real smartphone captures with background clutter, glare and occlusion, which is what a document scanner has to survive.
- **Fetch:** `python scripts/fetch_data.py` streams the archive once, verifies the published SHA-256 and keeps the selected frames under `data/input/smartdoc/`.
- **Limitations:** 150 frames is a subset; the frames are stills from short videos, so motion blur is limited; the cluttered-desk class still fails (0 of 30) and the README says so.
- **Committed data:** none. The archive stays outside Git history.

"""Entry point for the smart parking occupancy counter.

Run from this project directory:

    python src/main.py --video data/input/lot.mp4 --rois data/input/rois.json \
        --out-video data/output/annotated.mp4 --out-timeline data/output/timeline.csv
"""

from __future__ import annotations

import sys

from parking_occupancy.cli import main

if __name__ == "__main__":
    sys.exit(main())

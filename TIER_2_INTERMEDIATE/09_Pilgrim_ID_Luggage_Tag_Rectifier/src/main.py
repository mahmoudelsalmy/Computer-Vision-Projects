"""Project entry point.

Rectifies an ID card or luggage tag photograph: four-corner detection, a
perspective warp to a canonical aspect ratio, colour cast correction,
illumination flattening, local contrast enhancement, and optional text
extraction.

    python src/main.py data/input/tag.jpg
    python src/main.py data/input/tag.jpg --corners "120,80;900,100;880,600;100,580"
    python src/main.py data/input/tag.jpg --ocr --debug-dir data/output/debug

The pipeline is implemented in the ``tagrect`` package next to this file; this
module only exposes the command line.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tagrect.cli import main  # noqa: E402  (path set up above)

if __name__ == "__main__":
    raise SystemExit(main())

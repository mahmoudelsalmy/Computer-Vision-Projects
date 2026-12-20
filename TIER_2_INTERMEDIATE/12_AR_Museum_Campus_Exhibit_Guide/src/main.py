"""Entry point for the AR museum and campus exhibit guide.

Run from this directory:

    python src/main.py overlay data/input/frame.png \
        --calibration data/calibration/sample_calibration.json --marker-length 0.15

The pipeline lives in the ``ar_exhibit`` package next to this file; this
module only forwards to its command line interface.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ar_exhibit.cli import main  # noqa: E402  (import needs the path above)

if __name__ == "__main__":
    raise SystemExit(main())

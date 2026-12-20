"""Entry point: python src/main.py <image> --mm-per-pixel <scale>."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from coin_counter.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

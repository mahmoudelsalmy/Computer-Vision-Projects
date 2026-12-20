"""Entry point for the court line detector.

Usage:
    python src/main.py IMAGE [-o OUTPUT] [--corners "x,y;x,y;x,y;x,y"]
                             [--px-per-metre 40] [--debug-dir DIR] [--json]

The module only wires the command line to :mod:`cli`; the pipeline itself lives
in :mod:`detect`, :mod:`geometry` and :mod:`render`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

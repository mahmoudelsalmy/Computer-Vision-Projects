"""Entry point kept for compatibility; the implementation lives in ``src.cli``.

Run ``python -m src.cli IMAGE [options]`` or ``python src/main.py IMAGE [options]``.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import main

if __name__ == "__main__":
    sys.exit(main())

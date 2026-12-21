"""Entry point: ``python src/main.py IMAGE1 IMAGE2 ...``."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import main  # noqa: E402  (import after the path fix)

if __name__ == "__main__":
    raise SystemExit(main())

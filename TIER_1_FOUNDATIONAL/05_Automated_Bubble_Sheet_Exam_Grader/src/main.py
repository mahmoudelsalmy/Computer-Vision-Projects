"""Entry point for the bubble-sheet exam grader.

Examples:
    python src/main.py render-template
    python src/main.py grade data/input/sheet_01.jpg --key "ABCDA" --save-dir data/output
    python src/main.py grade sheet.jpg --key-file key.txt --corners "120,80;900,100;880,1200;100,1180"
    python src/main.py detect sheet.jpg --save-dir data/output
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bubblesheet.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

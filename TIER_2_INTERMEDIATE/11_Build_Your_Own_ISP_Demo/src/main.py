"""Compatibility entry point.

The pipeline lives in the modules next to this file; ``main`` simply forwards
to the command-line interface so older invocations keep working.

    python src/main.py run --input data/input/raw.tiff -o data/output/isp.png
"""

from cli import main

if __name__ == "__main__":
    raise SystemExit(main())

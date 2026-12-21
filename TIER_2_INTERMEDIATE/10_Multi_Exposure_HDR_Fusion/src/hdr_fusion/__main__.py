"""Allow ``python -m hdr_fusion``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

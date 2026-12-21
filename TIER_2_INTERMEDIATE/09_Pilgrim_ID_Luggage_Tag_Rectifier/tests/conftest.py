"""Shared test configuration.

The project keeps its code in ``src/`` rather than installing a package, so the
tests put that directory on the import path. Every test builds its own images;
none of them reads a file from disk except through ``tmp_path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture()
def clean_card_scene():
    """A front-facing card on a plain surface, with ground-truth corners."""
    import numpy as np

    from tagrect.synthetic import render_card, render_scene

    rng = np.random.default_rng(2026)
    card, lines, region = render_card(rng, width=480, lines=["TEST PERSON", "ID 123456"])
    image, quad, _ = render_scene(
        card, rng, scene_size=(600, 800), degrade=False, corner_jitter=0.0
    )
    return {"image": image, "quad": quad, "card": card, "lines": lines, "region": region}

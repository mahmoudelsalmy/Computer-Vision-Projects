"""Tests for the printable template layout and renderer."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from bubblesheet import template


def test_layout_places_every_bubble_inside_the_page():
    geometry = template.layout()
    assert len(geometry["cells"]) == template.N_QUESTIONS * template.N_CHOICES
    for cell in geometry["cells"]:
        cx, cy = cell["center"]
        radius = cell["radius"]
        assert radius < cx < geometry["width"] - radius
        assert radius < cy < geometry["height"] - radius


def test_layout_has_one_bubble_per_question_and_choice():
    geometry = template.layout()
    seen = {(cell["question"], cell["choice"]) for cell in geometry["cells"]}
    assert len(seen) == template.N_QUESTIONS * template.N_CHOICES
    assert max(cell["question"] for cell in geometry["cells"]) == template.N_QUESTIONS - 1
    assert max(cell["choice"] for cell in geometry["cells"]) == template.N_CHOICES - 1


def test_markers_are_three_squares_and_one_circle():
    shapes = [marker["shape"] for marker in template.layout()["markers"]]
    assert shapes.count("square") == 3
    assert shapes.count("circle") == 1
    assert shapes[-1] == "circle"


def test_render_returns_requested_size():
    image = template.render(620, 877)
    assert image.shape == (877, 620, 3)
    assert image.mean() > 200


def test_rendered_markers_are_solid_dark_blobs():
    image = template.render(620, 877)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for marker in template.layout(620, 877)["markers"]:
        cx, cy = (int(round(value)) for value in marker["center"])
        half = int(round(marker["size"] / 2.0))
        patch = gray[cy - half + 4:cy + half - 4, cx - half + 4:cx + half - 4]
        assert patch.size > 0
        assert patch.mean() < 40


def test_render_writes_png_and_pdf(tmp_path):
    image = template.render(620, 877)
    png_path = tmp_path / "sheet.png"
    pdf_path = tmp_path / "sheet.pdf"
    template.save_png(image, str(png_path))
    template.save_pdf(image, str(pdf_path), dpi=150)
    assert png_path.stat().st_size > 1000
    assert pdf_path.stat().st_size > 1000
    reloaded = cv2.imread(str(png_path))
    assert reloaded.shape == image.shape


def test_template_render_is_deterministic():
    first = template.render(400, 566)
    second = template.render(400, 566)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("width,height", [(620, 877), (1240, 1754)])
def test_bubble_radius_scales_with_width(width, height):
    geometry = template.layout(width, height)
    assert geometry["radius"] == pytest.approx(template.BUBBLE_RADIUS * width)

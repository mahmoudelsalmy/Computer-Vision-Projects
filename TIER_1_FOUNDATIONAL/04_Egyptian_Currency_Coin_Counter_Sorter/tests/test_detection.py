"""Circle detection: known radii, empty input and unreadable input."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from conftest import make_scene
from coin_counter.detection import (
    Circle,
    DetectionParams,
    ImageReadError,
    detect_circles,
    read_image,
    to_gray,
)


def test_detects_single_coin_of_known_radius(single_coin_image):
    circles = detect_circles(single_coin_image)
    assert len(circles) == 1
    circle = circles[0]
    assert abs(circle.x - 240) <= 3
    assert abs(circle.y - 240) <= 3
    assert abs(circle.radius - 70) <= 3
    assert circle.diameter_px == pytest.approx(2 * circle.radius)


def test_detects_two_separated_coins(two_coin_image):
    circles = detect_circles(two_coin_image)
    assert len(circles) == 2
    centres = sorted((c.x, c.y) for c in circles)
    assert abs(centres[0][0] - 160) <= 4
    assert abs(centres[1][0] - 400) <= 4


def test_radius_estimate_tracks_rendered_radius():
    radii = [40, 50, 60]
    for radius in radii:
        image = make_scene(size=480, coins=((240, 240, radius),))
        circles = detect_circles(image)
        assert len(circles) == 1
        assert abs(circles[0].radius - radius) <= 3, radius


def test_blank_image_returns_no_circles(blank_image):
    assert detect_circles(blank_image) == []


def test_min_radius_excludes_small_circles():
    image = make_scene(size=480, coins=((240, 240, 30),))
    strict = DetectionParams(min_radius=50)
    assert detect_circles(image, strict) == []


def test_detection_is_deterministic(two_coin_image):
    first = detect_circles(two_coin_image)
    second = detect_circles(two_coin_image)
    assert first == second


def test_detection_sorted_by_position(two_coin_image):
    circles = detect_circles(two_coin_image)
    assert circles == sorted(circles, key=lambda c: (c.y, c.x))


def test_empty_array_is_rejected():
    with pytest.raises(ValueError):
        detect_circles(np.zeros((0, 0, 3), dtype=np.uint8))


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        DetectionParams(blur_ksize=4)
    with pytest.raises(ValueError):
        DetectionParams(min_radius=0)
    with pytest.raises(ValueError):
        DetectionParams(min_radius=80, max_radius=40)


def test_read_image_missing_file(tmp_path):
    with pytest.raises(ImageReadError):
        read_image(tmp_path / "absent.jpg")


def test_read_image_unreadable_file(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"this is not an image")
    with pytest.raises(ImageReadError):
        read_image(broken)


def test_read_image_roundtrip(tmp_path, single_coin_image):
    path = tmp_path / "coin.png"
    assert cv2.imwrite(str(path), single_coin_image)
    loaded = read_image(path)
    assert loaded.shape == single_coin_image.shape


def test_to_gray_accepts_grey_and_bgr(single_coin_image):
    grey = to_gray(single_coin_image)
    assert grey.ndim == 2
    assert to_gray(grey).ndim == 2
    with pytest.raises(ValueError):
        to_gray(np.zeros((4, 4, 5), dtype=np.uint8))


def test_circle_diameter_property():
    assert Circle(x=1, y=2, radius=10).diameter_px == 20.0

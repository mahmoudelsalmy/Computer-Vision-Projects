"""Circle detection: known radii, empty input and unreadable input."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from conftest import make_scene
from coin_counter.detection import (
    boundary_axes,
    refine_circle,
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
    # The measured diameter now comes from the sub-pixel edge fit when it is
    # accepted, so it is close to but not exactly twice the integer Hough radius.
    assert abs(circle.diameter_px - 2 * circle.radius) <= 4.0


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


def test_default_parameters_match_training_selected_public_operating_point():
    params = DetectionParams()
    assert (params.blur_ksize, params.dp, params.min_dist) == (5, 1.5, 110.0)
    assert (params.param2, params.min_radius, params.max_radius) == (35.0, 35, 110)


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


def _render_coin(diameter_px: int, tilt_deg: float = 0.0) -> np.ndarray:
    """Render one isolated coin with a known diameter and optional orthographic tilt."""
    radius = diameter_px // 2
    size = diameter_px + 100
    image = np.full((size, size), 190, dtype=np.uint8)
    centre = (size // 2, size // 2)
    cv2.circle(image, centre, radius, 75, -1, cv2.LINE_AA)
    cv2.circle(image, centre, radius, 35, 2, cv2.LINE_AA)
    image = cv2.GaussianBlur(image, (3, 3), 0.7)
    if tilt_deg:
        scale_y = float(np.cos(np.deg2rad(tilt_deg)))
        transform = np.array(
            [[1.0, 0.0, 0.0], [0.0, scale_y, centre[1] * (1.0 - scale_y)]],
            dtype=np.float32,
        )
        image = cv2.warpAffine(image, transform, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=190)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def test_subpixel_refinement_lowers_the_mean_diameter_error():
    """Across several diameters the refined measurement must beat the integer radius."""
    integer_errors, refined_errors = [], []
    for diameter in (80, 90, 100, 110):
        circle = detect_circles(_render_coin(diameter))[0]
        assert circle.refined_radius is not None
        integer_errors.append(abs(2.0 * circle.radius - diameter))
        refined_errors.append(abs(circle.diameter_px - diameter))
    assert np.mean(refined_errors) < np.mean(integer_errors)


def test_refinement_can_be_disabled():
    image = _render_coin(90)
    plain = detect_circles(image, DetectionParams(refine_subpixel=False))
    refined = detect_circles(image)
    assert plain[0].refined_radius is None
    assert plain[0].diameter_px == 2.0 * plain[0].radius
    assert refined[0].refined_radius is not None


def test_foreshortened_coin_is_measured_on_its_major_axis():
    image = _render_coin(100, tilt_deg=30)
    circles = detect_circles(image)
    assert circles, "the tilted coin should still be detected"
    circle = circles[0]
    assert circle.axis_ratio is not None and circle.axis_ratio < 0.95
    # The circle radius reports the foreshortened minor axis; the major axis keeps
    # the physical diameter, so the refined diameter must be the closer of the two.
    assert abs(circle.diameter_px - 100.0) < abs(2.0 * circle.radius - 100.0)


def test_blank_patch_leaves_the_hough_radius_untouched():
    circle = Circle(x=50, y=50, radius=20)
    refined = refine_circle(circle, np.empty((0, 2), dtype=np.float64))
    assert refined.refined_radius is None
    assert refined.diameter_px == 40.0


def test_boundary_axes_recovers_a_known_ellipse():
    angles = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    points = np.column_stack([40.0 * np.cos(angles), 20.0 * np.sin(angles)])
    semi_major, semi_minor = boundary_axes(points)
    assert abs(semi_major - 40.0) < 1.0
    assert abs(semi_minor - 20.0) < 1.0

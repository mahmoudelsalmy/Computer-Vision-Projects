import cv2
import numpy as np

from src.segment import (
    Component,
    binarize,
    connected_components,
    group_components,
    normalize_crop,
    sort_reading_order,
    to_gray,
)


def test_binarize_handles_dark_ink_on_light_background():
    canvas = np.full((64, 64), 240, dtype=np.uint8)
    cv2.rectangle(canvas, (20, 20), (40, 40), 20, -1)
    binary = binarize(canvas)
    assert binary.dtype == np.uint8
    assert set(np.unique(binary)).issubset({0, 255})
    assert binary[30, 30] == 255  # ink
    assert binary[2, 2] == 0  # background


def test_binarize_handles_light_ink_on_dark_background():
    canvas = np.zeros((64, 64), dtype=np.uint8)
    cv2.rectangle(canvas, (20, 20), (40, 40), 255, -1)
    binary = binarize(canvas)
    assert binary[30, 30] == 255
    assert binary[2, 2] == 0


def test_binarize_rejects_unknown_method():
    with np.testing.assert_raises(ValueError):
        binarize(np.zeros((16, 16), dtype=np.uint8), method="magic")


def test_to_gray_converts_colour_and_rejects_none():
    colour = np.zeros((8, 8, 3), dtype=np.uint8)
    assert to_gray(colour).shape == (8, 8)
    with np.testing.assert_raises(ValueError):
        to_gray(None)


def test_normalize_crop_shape_scale_and_centring():
    crop = np.zeros((20, 12), dtype=np.uint8)
    crop[4:16, 3:9] = 255  # ink 12 px tall, 6 px wide
    normalised = normalize_crop(crop, size=32, ink_fraction=0.5)
    assert normalised.shape == (32, 32)
    assert normalised.dtype == np.uint8

    ys, xs = np.nonzero(normalised > 127)
    assert ys.max() - ys.min() + 1 == 16  # longest side scaled to 0.5 * 32
    assert xs.max() - xs.min() + 1 == 8
    centre_y = (ys.max() + ys.min()) / 2
    centre_x = (xs.max() + xs.min()) / 2
    assert abs(centre_y - 15.5) <= 1.5
    assert abs(centre_x - 15.5) <= 1.5


def test_normalize_crop_empty_input_returns_black_canvas():
    for empty in (np.zeros((10, 10), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8), None):
        result = normalize_crop(empty, size=32)
        assert result.shape == (32, 32)
        assert result.max() == 0


def test_connected_components_finds_and_filters_blobs():
    canvas = np.zeros((80, 80), dtype=np.uint8)
    cv2.rectangle(canvas, (10, 10), (30, 30), 255, -1)
    cv2.rectangle(canvas, (50, 10), (70, 30), 255, -1)
    canvas[75, 75] = 255  # single pixel of noise

    components = connected_components(canvas, min_area=20)
    assert len(components) == 2
    assert all(component.crop.shape == (32, 32) for component in components)

    with_noise = connected_components(canvas, min_area=1)
    assert len(with_noise) == 3


def test_connected_components_handles_empty_input():
    assert connected_components(np.zeros((0, 0), dtype=np.uint8)) == []
    assert connected_components(None) == []


def test_group_components_attaches_a_dot_to_its_letter_body():
    canvas = np.zeros((60, 40), dtype=np.uint8)
    cv2.rectangle(canvas, (10, 25), (30, 45), 255, -1)  # letter body
    cv2.circle(canvas, (20, 12), 3, 255, -1)  # dot above the body

    components = connected_components(canvas, min_area=5)
    assert len(components) == 2

    grouped = group_components(components)
    assert len(grouped) == 1
    assert grouped[0].h > components[0].h


def test_group_components_keeps_separate_letters_apart():
    canvas = np.zeros((40, 80), dtype=np.uint8)
    cv2.rectangle(canvas, (5, 10), (25, 30), 255, -1)
    cv2.rectangle(canvas, (50, 10), (70, 30), 255, -1)
    components = connected_components(canvas, min_area=5)
    assert len(group_components(components)) == 2


def test_sort_reading_order_is_right_to_left_by_line():
    first = Component(x=5, y=10, w=10, h=10, area=50, crop=np.zeros((32, 32), np.uint8))
    second = Component(x=40, y=10, w=10, h=10, area=50, crop=np.zeros((32, 32), np.uint8))
    lower = Component(x=40, y=60, w=10, h=10, area=50, crop=np.zeros((32, 32), np.uint8))
    ordered = sort_reading_order([first, second, lower])
    assert [component.x for component in ordered] == [40, 5, 40]
    assert ordered[-1] is lower


def test_sort_reading_order_empty():
    assert sort_reading_order([]) == []

"""Tests for the end-to-end stitching pipeline and its CLI."""

import cv2
import numpy as np
import pytest

from src import cli
from src.errors import StitchingError
from src.stitch import load_image, stitch_images, validate_image
from tests.synthetic import crop, textured_scene


@pytest.fixture(scope="module")
def three_views():
    scene = textured_scene(1400, 800, seed=21)
    views = [
        crop(scene, 0, 0, 600, 450),
        crop(scene, 350, 0, 600, 450),
        crop(scene, 700, 0, 600, 450),
    ]
    return views, scene


def test_three_views_stitch_into_one_panorama(three_views):
    views, _ = three_views
    result = stitch_images(views)

    assert result.panorama.dtype == np.uint8
    assert result.panorama.ndim == 3 and result.panorama.shape[2] == 3
    assert 1290 <= result.panorama.shape[1] <= 1310
    assert 440 <= result.panorama.shape[0] <= 460
    # Views start at 0, 350 and 700 px with a 600 px width, so neighbouring views
    # overlap by 250 px and no pixel is covered by all three.
    assert result.coverage.max() == 2
    assert len(result.pairs) == 2
    assert all(report.inliers > 40 for report in result.pairs)
    assert all(report.overlap_ncc > 0.5 for report in result.pairs)


def test_stitched_panorama_matches_the_source_scene(three_views):
    views, scene = three_views
    result = stitch_images(views)

    expected = scene[0:450, 0:1300]
    height = min(result.panorama.shape[0], expected.shape[0])
    width = min(result.panorama.shape[1], expected.shape[1])
    difference = np.abs(
        result.panorama[:height, :width].astype(np.float32) - expected[:height, :width].astype(np.float32)
    )
    assert difference.mean() < 6.0, f"mean absolute error {difference.mean():.2f}"


def test_both_blend_methods_produce_the_same_geometry(three_views):
    views, _ = three_views
    feathered = stitch_images(views, blend_method="feather")
    multiband = stitch_images(views, blend_method="multiband")

    assert feathered.panorama.shape == multiband.panorama.shape
    difference = np.abs(feathered.panorama.astype(np.float32) - multiband.panorama.astype(np.float32))
    assert difference.mean() < 10.0


def test_grayscale_views_are_accepted(three_views):
    views, _ = three_views
    grey = [cv2.cvtColor(view, cv2.COLOR_BGR2GRAY) for view in views]
    result = stitch_images(grey)
    assert result.panorama.shape[2] == 3


def test_single_image_is_rejected(three_views):
    views, _ = three_views
    with pytest.raises(StitchingError, match="At least two"):
        stitch_images([views[0]])


def test_too_small_image_is_rejected():
    with pytest.raises(StitchingError, match="at least 32"):
        validate_image(np.zeros((16, 16, 3), dtype=np.uint8))


def test_wrong_dtype_is_rejected():
    with pytest.raises(StitchingError, match="8-bit"):
        validate_image(np.zeros((64, 64, 3), dtype=np.float32))


def test_unreadable_input_is_rejected(tmp_path):
    with pytest.raises(StitchingError, match="Cannot read image"):
        load_image(tmp_path / "does_not_exist.png")


def test_flat_views_fail_with_a_clear_message():
    flat = np.full((200, 200, 3), 90, dtype=np.uint8)
    other = np.full((200, 200, 3), 90, dtype=np.uint8)
    with pytest.raises(StitchingError, match="keypoints"):
        stitch_images([flat, other])


def test_unrelated_views_fail_with_a_clear_message():
    first = textured_scene(400, 300, seed=31)
    second = textured_scene(400, 300, seed=32)
    with pytest.raises(StitchingError):
        stitch_images([first, second])


def test_cli_writes_the_panorama(tmp_path, three_views):
    views, _ = three_views
    paths = []
    for index, view in enumerate(views):
        path = tmp_path / f"view_{index}.png"
        assert cv2.imwrite(str(path), view)
        paths.append(str(path))
    output = tmp_path / "panorama.jpg"

    assert cli.main(paths + ["-o", str(output), "-q"]) == 0
    written = cv2.imread(str(output))
    assert written is not None
    assert 1290 <= written.shape[1] <= 1310


def test_cli_returns_error_code_for_unreadable_inputs(tmp_path):
    assert cli.main([str(tmp_path / "a.png"), str(tmp_path / "b.png")]) == 2

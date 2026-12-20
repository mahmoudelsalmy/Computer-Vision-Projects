import cv2
import numpy as np
import pytest
from src.main import estimate_homography, stitch_pair, stitch_images


def textured_image(seed=7, height=260, width=420):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    for _ in range(18):
        center = (int(rng.integers(10, width - 10)), int(rng.integers(10, height - 10)))
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.circle(image, center, int(rng.integers(3, 15)), color, -1)
    return image


def test_stitch_pair_creates_panorama_from_overlapping_views():
    source = textured_image()
    moving = source[:, 50:].copy()
    panorama, stats = stitch_pair(source, moving)
    assert panorama.ndim == 3 and panorama.shape[2] == 3
    assert panorama.shape[1] >= source.shape[1]
    assert stats["good_matches"] >= stats["inliers"] >= 8


def test_blank_images_fail_with_clear_error():
    blank = np.zeros((120, 160, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        estimate_homography(blank, blank)


def test_invalid_image_is_rejected():
    with pytest.raises(ValueError):
        stitch_pair(np.zeros((20, 20), np.uint8), np.zeros((20, 20, 3), np.uint8))


def test_single_input_is_rejected():
    with pytest.raises(ValueError):
        stitch_images(["one.jpg"], "out.jpg")


def test_missing_input_is_reported(tmp_path):
    with pytest.raises(OSError):
        stitch_images([tmp_path / "a.jpg", tmp_path / "b.jpg"], tmp_path / "out.jpg")

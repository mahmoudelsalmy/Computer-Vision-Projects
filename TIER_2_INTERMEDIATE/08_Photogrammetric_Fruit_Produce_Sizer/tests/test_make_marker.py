"""The printed marker has to be the size the pipeline is told it is."""

from __future__ import annotations

import struct

import cv2
import pytest

from scripts import make_marker


def test_pixels_follow_the_printed_size() -> None:
    assert make_marker.pixels_for(50.0, 300) == 591
    assert make_marker.pixels_for(25.4, 100) == 100


def test_marker_decodes_and_measures_its_stated_size(tmp_path) -> None:
    out = tmp_path / "marker.png"
    assert make_marker.main(["--side-mm", "40", "--dpi", "200", "--out", str(out)]) == 0

    image = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(image)

    assert ids is not None and ids.ravel().tolist() == [0], "marker must decode from the PNG"
    side_px = float(((corners[0].reshape(-1, 2)[1] - corners[0].reshape(-1, 2)[0]) ** 2).sum() ** 0.5)
    side_mm = side_px / 200 * 25.4
    assert side_mm == pytest.approx(40.0, abs=0.5), f"black square printed as {side_mm:.2f} mm"


def test_png_records_its_resolution(tmp_path) -> None:
    out = tmp_path / "marker.png"
    make_marker.main(["--side-mm", "30", "--dpi", "300", "--out", str(out)])
    data = out.read_bytes()
    offset = data.index(b"pHYs")
    ppm = struct.unpack(">I", data[offset + 4:offset + 8])[0]
    assert round(ppm * 0.0254) == 300


def test_square_shape_needs_no_dictionary(tmp_path) -> None:
    out = tmp_path / "square.png"
    assert make_marker.main(["--shape", "square", "--side-mm", "50", "--out", str(out)]) == 0
    image = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    assert image[image.shape[0] // 2, image.shape[1] // 2] == 0, "centre must be black"
    assert image[0, 0] == 255, "quiet zone must be white"

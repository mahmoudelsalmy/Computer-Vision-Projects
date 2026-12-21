"""Tests for the real-image check.

These use the five committed photographs, so they need no network and no camera,
and they pin the numbers quoted in the README: if a change to the detector
alters what it finds on real photographs, that is worth knowing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ar_exhibit import cli, realcheck

REAL_IMAGES = Path(__file__).resolve().parents[1] / "data" / "real_images"

EXPECTED_COUNTS = {
    "choriginal.jpg": 17,
    "chocclusion_original.jpg": 13,
    "diamondmarkers.jpg": 0,
    "gboriginal.jpg": 0,
    "singlemarkersoriginal.jpg": 6,
}


def test_every_published_photograph_is_present():
    names = {path.name for path in realcheck.list_images(REAL_IMAGES)}
    assert names == set(EXPECTED_COUNTS)


def test_every_published_photograph_has_a_documented_dictionary():
    for name in EXPECTED_COUNTS:
        assert name in realcheck.KNOWN_DICTIONARIES


def test_detection_counts_match_the_readme():
    checks = realcheck.check_directory(REAL_IMAGES)
    assert {check.name: check.count for check in checks} == EXPECTED_COUNTS


def test_the_chessboard_photographs_are_found_under_their_own_dictionary():
    check = realcheck.check_image(REAL_IMAGES / "choriginal.jpg", "DICT_6X6_250")
    assert check.marker_ids == list(range(17))
    assert check.duplicate_ids == []
    assert check.side_lengths_px and min(check.side_lengths_px) > 15


def test_a_wrong_dictionary_reports_a_marker_that_is_not_there():
    """The control run is why the dictionary has to match the print."""
    check = realcheck.check_image(REAL_IMAGES / "singlemarkersoriginal.jpg", "DICT_6X6_250")
    assert check.count == 6
    assert check.control_dictionary == "DICT_4X4_50"
    assert check.control_ids == [17]


def test_the_diamond_board_returns_nothing_with_a_square_marker_detector():
    check = realcheck.check_image(REAL_IMAGES / "diamondmarkers.jpg", "DICT_4X4_50")
    assert check.count == 0


def test_an_unknown_file_uses_the_dictionary_it_is_given(tmp_path):
    copy = tmp_path / "mine.png"
    copy.write_bytes((REAL_IMAGES / "choriginal.jpg").read_bytes())
    check = realcheck.check_image(copy, "DICT_6X6_250")
    assert check.count == 17


def test_list_images_rejects_an_empty_directory(tmp_path):
    with pytest.raises(ValueError):
        realcheck.list_images(tmp_path)


def test_list_images_rejects_a_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        realcheck.list_images(tmp_path / "absent")


def test_list_images_can_recurse(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "frame.png").write_bytes((REAL_IMAGES / "choriginal.jpg").read_bytes())
    # A directory whose only images are nested is empty as far as a flat scan goes.
    with pytest.raises(ValueError):
        realcheck.list_images(tmp_path)
    assert len(realcheck.list_images(tmp_path, recursive=True)) == 1


@pytest.mark.parametrize(
    "name, expected",
    [
        ("apriltag36h11_150mm_1.5m_30deg_03.png", (150, 1.5, 30, 3)),
        ("apriltag36h11_100mm_4m_0deg_1.jpg", (100, 4.0, 0, 1)),
    ],
)
def test_parse_capture_name_reads_the_documented_scheme(name, expected):
    parsed = realcheck.parse_capture_name(name)
    assert parsed is not None
    size, distance, angle, index = expected
    assert parsed["size_mm"] == size
    assert parsed["distance_m"] == distance
    assert parsed["angle_deg"] == angle
    assert parsed["index"] == index


def test_parse_capture_name_rejects_other_names():
    assert realcheck.parse_capture_name("choriginal.jpg") is None
    assert realcheck.parse_capture_name("frame_0001.png") is None


def test_summarise_captures_groups_by_distance_and_angle():
    checks = [
        realcheck.ImageCheck("t_150mm_1m_0deg_1.png", 10, 10, "DICT_4X4_50", [3], [12.0], "DICT_4X4_50", []),
        realcheck.ImageCheck("t_150mm_1m_0deg_2.png", 10, 10, "DICT_4X4_50", [], [], "DICT_4X4_50", []),
        realcheck.ImageCheck("t_150mm_2m_30deg_1.png", 10, 10, "DICT_4X4_50", [1], [9.0], "DICT_4X4_50", []),
    ]
    rows = realcheck.summarise_captures(checks)
    assert len(rows) == 2
    assert rows[0]["distance_m"] == 1.0
    assert rows[0]["frames"] == 2
    assert rows[0]["frames_with_a_marker"] == 1
    assert rows[0]["detection_rate"] == pytest.approx(0.5)
    assert rows[1]["detection_rate"] == pytest.approx(1.0)


def test_summarise_captures_ignores_names_that_do_not_follow_the_scheme():
    checks = [realcheck.ImageCheck("choriginal.jpg", 640, 480, "DICT_6X6_250", [0], [20.0], "DICT_4X4_50", [])]
    assert realcheck.summarise_captures(checks) == []


def test_the_directory_command_reports_every_photograph(capsys):
    assert cli.main(["detect", str(REAL_IMAGES)]) == 0
    output = capsys.readouterr().out
    assert "5 images" in output
    assert "3 with at least one marker" in output
    assert "36 markers detected" in output


def test_the_directory_command_can_print_json(capsys):
    import json

    assert cli.main(["detect", str(REAL_IMAGES), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 5
    assert {row["image"]: row["markers"] for row in rows} == EXPECTED_COUNTS

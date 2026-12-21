"""Tests for answer-key parsing and score computation."""

from __future__ import annotations

import pytest

from bubblesheet import grading, scoring, template


def questions_from_letters(letters):
    results = []
    for index, letter in enumerate(letters):
        status = scoring.STATUS_ANSWERED if letter else scoring.STATUS_BLANK
        results.append(scoring.QuestionResult(index, letter, status, [0.0] * template.N_CHOICES))
    return results


def test_parse_compact_key():
    assert grading.parse_key("ABCDE") == ["A", "B", "C", "D", "E"]


def test_parse_spaced_and_numbered_keys():
    assert grading.parse_key("A B C D") == ["A", "B", "C", "D"]
    assert grading.parse_key("1 A\n2 C\n3 B") == ["A", "C", "B"]
    assert grading.parse_key("1. A\n2) b") == ["A", "B"]


def test_parse_rejects_invalid_letters():
    with pytest.raises(ValueError):
        grading.parse_key("ABFZ")


def test_parse_rejects_empty_key():
    with pytest.raises(ValueError):
        grading.parse_key("   ")


def test_load_key_from_file(tmp_path):
    path = tmp_path / "key.txt"
    path.write_text("1 A\n2 B\n", encoding="utf-8")
    assert grading.load_key(path) == ["A", "B"]


def test_score_counts_correct_blank_and_wrong():
    answers = ["A", "B", "", "D"]
    report = grading.compare_answers(questions_from_letters(answers), ["A", "C", "A", "D"])
    assert report.correct == 2
    assert report.total == 4
    assert report.percent == pytest.approx(50.0)
    assert report.blank_questions == [3]
    assert report.incorrect_questions == [2]


def test_multiple_marked_questions_are_reported_for_review_not_scored():
    questions = questions_from_letters(["A", ""])
    questions[1].status = scoring.STATUS_MULTIPLE
    report = grading.compare_answers(questions, ["A", "B"])
    assert report.correct == 1
    assert report.review_questions == [2]
    assert report.blank_questions == []


def test_wrong_number_of_questions_raises():
    questions = questions_from_letters(["A"] * 5)
    with pytest.raises(grading.KeyMismatchError):
        grading.compare_answers(questions, ["A"] * 4)
    with pytest.raises(grading.KeyMismatchError):
        grading.compare_answers(questions, ["A"] * 6)


def test_full_marks_report():
    questions = questions_from_letters(["A", "B", "C"])
    report = grading.compare_answers(questions, ["A", "B", "C"])
    assert report.correct == 3
    assert report.percent == pytest.approx(100.0)
    assert report.as_dict()["percent"] == 100.0

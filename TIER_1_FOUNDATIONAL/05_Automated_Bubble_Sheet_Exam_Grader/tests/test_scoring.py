"""Tests for bubble scoring: filled, blank, multiple and unreadable sheets."""

from __future__ import annotations

import numpy as np
import pytest

from bubblesheet import grid, imageops, scoring, synth, template


def score_marks(marks, **kwargs):
    rng = np.random.default_rng(5)
    sheet = synth.fill_sheet(marks, rng=rng)
    gray = imageops.to_gray(sheet)
    geometry = template.layout()
    located = grid.locate_grid(gray, geometry)
    return scoring.score_sheet(grid.binarize(gray), located.cells, **kwargs)


def test_fully_filled_sheet_scores_every_question_as_a():
    marks = [[0] for _ in range(template.N_QUESTIONS)]
    result = score_marks(marks)
    assert [question.answer for question in result.questions] == ["A"] * template.N_QUESTIONS
    assert all(question.status == scoring.STATUS_ANSWERED for question in result.questions)
    assert not [question for question in result.questions if question.needs_review]


def test_blank_sheet_reports_every_question_blank():
    result = score_marks([[] for _ in range(template.N_QUESTIONS)])
    assert all(question.answer == "" for question in result.questions)
    assert all(question.status == scoring.STATUS_BLANK for question in result.questions)


def test_multiple_marked_question_is_flagged_for_review():
    marks = [[0] for _ in range(template.N_QUESTIONS)]
    marks[6] = [1, 3]
    result = score_marks(marks)
    flagged = result.questions[6]
    assert flagged.status == scoring.STATUS_MULTIPLE
    assert flagged.answer == ""
    assert flagged.needs_review
    others = [question for question in result.questions if question.question != 6]
    assert all(question.status == scoring.STATUS_ANSWERED for question in others)


def test_filled_bubble_has_higher_fill_than_empty_bubble():
    marks = [[0] for _ in range(template.N_QUESTIONS)]
    result = score_marks(marks)
    fills = result.questions[0].fills
    assert fills[0] > 0.6
    assert max(fills[1:]) < 0.2


def test_light_stray_mark_does_not_beat_a_filled_bubble():
    result = scoring.decide_question(0, [0.95, 0.40, 0.02, 0.01, 0.0])
    assert result.answer == "A"
    assert result.status == scoring.STATUS_ANSWERED


def test_second_strong_mark_is_flagged():
    result = scoring.decide_question(0, [0.95, 0.80, 0.02, 0.01, 0.0])
    assert result.status == scoring.STATUS_MULTIPLE


def test_fill_below_minimum_is_blank():
    result = scoring.decide_question(0, [0.10, 0.05, 0.02, 0.01, 0.0])
    assert result.status == scoring.STATUS_BLANK


def test_answer_letters_map_to_choice_index():
    for index, letter in enumerate(template.CHOICE_LETTERS):
        values = [0.0] * template.N_CHOICES
        values[index] = 0.9
        assert scoring.decide_question(0, values).answer == letter


def test_threshold_parameters_are_respected():
    values = [0.45, 0.0, 0.0, 0.0, 0.0]
    assert scoring.decide_question(0, values, min_fill=0.30).answer == "A"
    assert scoring.decide_question(0, values, min_fill=0.60).status == scoring.STATUS_BLANK


def test_unreadable_input_raises():
    from bubblesheet import pipeline

    with pytest.raises(FileNotFoundError):
        pipeline.grade_image("/nonexistent/sheet.png")

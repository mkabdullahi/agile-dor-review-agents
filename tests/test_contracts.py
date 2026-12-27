import pytest

from shared.schemas import JudgeFeedback


def test_judge_feedback_valid():
    fb = JudgeFeedback(status="fail", dor_score=25, feedback="Needs testable AC and story split.")
    assert fb.dor_score == 25


def test_judge_feedback_rejects_out_of_range_score():
    with pytest.raises(ValueError):
        JudgeFeedback(status="pass", dor_score=150, feedback="Too high")

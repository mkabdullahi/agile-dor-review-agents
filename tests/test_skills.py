import pathlib

from agents.builder.skills.scripts.validate_spec import REQUIRED_SECTIONS, validate_gherkin_spec
from agents.researcher.skills.scripts.score_dor import score_invest_dor

FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "sample_user_story.json"


def test_score_invest_dor_flags_incomplete_story():
    result = score_invest_dor(FIXTURE.read_text(encoding="utf-8"))
    assert result["success"] is True
    assert result["ready_for_sprint"] is False
    assert result["dor_score"] < 50
    assert any("vague" in g.lower() for g in result["gaps"])
    assert any("8 pts" in g for g in result["gaps"])


def test_validate_gherkin_spec_requires_keywords_and_sections():
    complete = (
        "\n\n".join(f"{s}\nDetails." for s in REQUIRED_SECTIONS)
        + "\n\nGiven a user\nWhen they pay\nThen checkout succeeds"
    )
    assert validate_gherkin_spec(complete)["success"] is True
    assert validate_gherkin_spec("## Refined User Story\nNo Gherkin")["success"] is False

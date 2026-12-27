"""Deterministic validator for Gherkin acceptance criteria specs."""

from __future__ import annotations

from typing import Any

REQUIRED_SECTIONS = [
    "## Refined User Story",
    "## Gherkin Acceptance Criteria",
    "## Story Split Proposal",
    "## Dependencies & Risks",
    "## Definition of Done Checklist",
]
GHERKIN_KEYWORDS = ("Given ", "When ", "Then ")


def validate_gherkin_spec(markdown_text: str) -> dict[str, Any]:
    missing_sections = [s for s in REQUIRED_SECTIONS if s not in markdown_text]
    missing_gherkin = [kw.strip() for kw in GHERKIN_KEYWORDS if kw not in markdown_text]
    ok = not missing_sections and not missing_gherkin
    return {
        "success": ok,
        "missing_sections": missing_sections,
        "missing_gherkin_keywords": missing_gherkin,
        "message": "Spec valid." if ok else "Missing required sections or Given/When/Then clauses.",
    }

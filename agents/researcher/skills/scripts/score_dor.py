"""Deterministic INVEST & Definition of Ready (DoR) scorer for Agile user stories."""

from __future__ import annotations

import json
from typing import Any

VAGUE_TERMS = ("faster", "better", "improve", "reliable", "scalable", "easy", "soon", "asap")


def score_invest_dor(ticket_json: str) -> dict[str, Any]:
    """Score a user story against common enterprise DoR criteria."""
    try:
        ticket = json.loads(ticket_json)
    except json.JSONDecodeError as exc:
        return {"success": False, "message": f"Invalid JSON ticket: {exc}"}

    score = 100
    gaps: list[str] = []

    story = str(ticket.get("story", "")).lower()
    if "as a " not in story or "i want " not in story:
        score -= 15
        gaps.append("Story does not follow 'As a <role>, I want <capability>, so that <value>' format.")

    vague_hits = [term for term in VAGUE_TERMS if term in story or term in str(ticket.get("title", "")).lower()]
    if vague_hits:
        score -= 15
        gaps.append(f"Contains unmeasurable vague terms: {', '.join(sorted(set(vague_hits)))}.")

    ac = ticket.get("acceptance_criteria", [])
    if not ac:
        score -= 25
        gaps.append("Missing testable acceptance criteria.")

    points = ticket.get("story_points")
    if isinstance(points, (int, float)) and points > 8:
        score -= 20
        gaps.append(f"Story estimate ({points} pts) exceeds sprint slice limit of 8 pts; split recommended.")

    if not ticket.get("has_owner", False):
        score -= 10
        gaps.append("Missing accountable owner / PO confirmation.")

    if not ticket.get("has_test_notes", False):
        score -= 15
        gaps.append("Missing QA / test strategy notes.")

    score = max(0, score)
    return {
        "success": True,
        "ticket_id": ticket.get("ticket_id", "UNKNOWN"),
        "dor_score": score,
        "ready_for_sprint": score >= 80 and len(gaps) == 0,
        "gaps": gaps,
    }

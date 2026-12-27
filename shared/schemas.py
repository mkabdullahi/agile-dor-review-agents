"""Shared Pydantic contracts for Agile Definition of Ready (DoR) reviews."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class JudgeFeedback(BaseModel):
    status: Literal["pass", "fail"] = Field(
        description="Whether the user story meets Definition of Ready ('pass') or needs refinement ('fail')."
    )
    dor_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Estimated Definition of Ready score from 0 to 100.",
    )
    feedback: str = Field(
        description="Ambiguities, missing dependencies, or missing testable acceptance criteria if 'fail'."
    )

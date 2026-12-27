from google.adk.agents import Agent

from shared.llm_factory import create_llm
from shared.schemas import JudgeFeedback

judge = Agent(
    name="judge",
    model=create_llm(),
    instruction="""
    You are a strict Scrum Definition of Ready (DoR) Gatekeeper.
    Evaluate 'research_findings' against the user story.
    Return status='fail' if vague requirements, splitting recommendations, dependencies, or testable metrics are missing.
    Return status='pass' only when the refinement analysis is sprint-ready.
    """,
    output_schema=JudgeFeedback,
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
)
root_agent = judge

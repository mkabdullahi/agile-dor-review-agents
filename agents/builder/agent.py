import pathlib

from google.adk.agents import Agent
from google.adk.skills import load_skill_from_dir
from google.adk.tools.skill_toolset import SkillToolset

from shared.llm_factory import create_llm

skill_dir = pathlib.Path(__file__).parent / "skills"
builder = Agent(
    name="builder",
    model=create_llm(),
    instruction="""
    You are a Senior Agile Delivery Lead.
    Convert the approved DoR findings into a sprint-ready Markdown specification containing:
    - ## Refined User Story
    - ## Gherkin Acceptance Criteria (with Given / When / Then scenarios)
    - ## Story Split Proposal
    - ## Dependencies & Risks
    - ## Definition of Done Checklist
    Validate with validate_gherkin_spec before returning.
    """,
    tools=[SkillToolset(skills=[load_skill_from_dir(skill_dir)])],
)
root_agent = builder

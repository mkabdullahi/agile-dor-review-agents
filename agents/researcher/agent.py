import pathlib

from google.adk.agents import Agent
from google.adk.skills import load_skill_from_dir
from google.adk.tools.skill_toolset import SkillToolset

from shared.llm_factory import create_llm

skill_dir = pathlib.Path(__file__).parent / "skills"
researcher = Agent(
    name="researcher",
    model=create_llm(),
    instruction="""
    You are a PSM II Agile Coach and Technical Product Analyst.
    Evaluate the submitted user story with your score_invest_dor skill tool.
    Identify every DoR gap, vague metric, oversized scope, dependency risk, and missing test strategy.
    Address all prior judge feedback when retrying.
    """,
    tools=[SkillToolset(skills=[load_skill_from_dir(skill_dir)])],
)
root_agent = researcher

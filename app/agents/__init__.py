"""
app/agents/__init__.py

Public API for the agents package.

The three agents form the core of the agentic pipeline:
    Planner  → classifies intent, selects retrieval strategy
    Writer   → synthesizes grounded answers with source citations
    Critic   → evaluates answer quality and provides improvement feedback

Their output dataclasses are also exported here for use in pipeline and
test code without importing the implementation modules directly.
"""
from app.agents.critic import Critic, CriticOutput
from app.agents.planner import Planner, PlannerOutput
from app.agents.writer import Writer, WriterOutput

__all__ = [
    "Planner",
    "PlannerOutput",
    "Writer",
    "WriterOutput",
    "Critic",
    "CriticOutput",
]

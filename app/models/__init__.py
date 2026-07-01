"""
app/models/__init__.py

Public API for the models package.

All agent and strategy modules should import from here rather than from
the submodules directly, so callers are insulated from internal reorganization.
"""
from app.models.embeddings import get_embeddings
from app.models.llm import LLM, ModelRole, get_llm

__all__ = [
    "LLM",
    "ModelRole",
    "get_llm",
    "get_embeddings",
]

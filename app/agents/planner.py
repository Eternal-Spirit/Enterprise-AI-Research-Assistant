"""
app/agents/planner.py

Query intent classifier and retrieval strategy selector.

The Planner is the FIRST component in the agentic pipeline. It analyzes the
user's question and decides WHAT retrieval strategies the pipeline should
execute — it does NOT simply rewrite the query.

Decision dimensions:
  - Intent: factual / research / multi_hop / ambiguous
  - needs_decomposition: split into sub-questions (multi_hop only)
  - needs_hyde: retrieve in "answer space" (research/ambiguous)
  - needs_bm25: include keyword search (almost always, especially technical docs)
  - needs_rerank: cross-encoder rerank the merged candidates

Key design decisions:
  - Uses get_llm(ModelRole.PLANNER) — model name/temperature never appears here.
  - PlannerOutput is a typed dataclass consumed downstream by retrieve_from_plan().
  - Single LLM call at temperature=0.0 for deterministic classification.
  - Defensive JSON parsing + field validation with graceful fallback to safe
    hybrid-retrieval defaults on any failure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from app.models.llm import LLM, ModelRole, get_llm
from app.utils.helpers import parse_json_response
from app.utils.prompts import build_planner_prompt

logger = logging.getLogger(__name__)

_VALID_INTENTS = frozenset({"factual", "research", "multi_hop", "ambiguous"})


@dataclass
class PlannerOutput:
    """
    Typed output from the Planner agent.

    Consumed by:
      - app.rag.retrieve.retrieve_from_plan()  (drives strategy selection)
      - app.pipeline.research_pipeline         (stored in PipelineResult.plan)

    Fields:
        intent:             Classified question type.
        query:              Refined search query (may equal the original question).
        needs_decomposition: True → run decomposition_search for sub-questions.
        needs_hyde:         True → run hyde_search for "answer space" retrieval.
        needs_bm25:         True → include BM25 sparse retrieval (+ RRF fusion).
        needs_rerank:       True → cross-encoder rerank the merged candidates.
        reason:             One-sentence explanation of the strategy choice.
    """
    intent: str
    query: str
    needs_decomposition: bool
    needs_hyde: bool
    needs_bm25: bool
    needs_rerank: bool
    reason: str

    def to_dict(self) -> dict:
        """Serialize for logging and PipelineResult serialization."""
        return {
            "intent": self.intent,
            "query": self.query,
            "needs_decomposition": self.needs_decomposition,
            "needs_hyde": self.needs_hyde,
            "needs_bm25": self.needs_bm25,
            "needs_rerank": self.needs_rerank,
            "reason": self.reason,
        }


def _safe_fallback(query: str, reason: str = "Plan parsing failed; using safe hybrid defaults.") -> PlannerOutput:
    """Safe hybrid-retrieval plan used when the LLM output cannot be parsed."""
    return PlannerOutput(
        intent="ambiguous",
        query=query,
        needs_decomposition=False,
        needs_hyde=False,
        needs_bm25=True,
        needs_rerank=True,
        reason=reason,
    )


def _validate_and_build(parsed: dict, original_question: str) -> PlannerOutput:
    """
    Sanitize parsed JSON fields and build a PlannerOutput.

    Unknown intent values are coerced to "ambiguous" rather than raising —
    a local LLM may occasionally produce a novel label.
    """
    intent = str(parsed.get("intent", "ambiguous")).lower().strip()
    if intent not in _VALID_INTENTS:
        logger.warning("Planner: unknown intent %r; treating as 'ambiguous'.", intent)
        intent = "ambiguous"

    query = str(parsed.get("query", original_question)).strip() or original_question

    return PlannerOutput(
        intent=intent,
        query=query,
        needs_decomposition=bool(parsed.get("needs_decomposition", False)),
        needs_hyde=bool(parsed.get("needs_hyde", False)),
        needs_bm25=bool(parsed.get("needs_bm25", True)),
        needs_rerank=bool(parsed.get("needs_rerank", True)),
        reason=str(parsed.get("reason", "")).strip(),
    )


class Planner:
    """
    Analyzes user questions and emits a PlannerOutput that drives retrieval
    strategy selection in ResearchPipeline.

    The Planner performs ONE LLM call (temperature=0 for determinism) and
    returns a strongly-typed PlannerOutput dataclass. All model configuration
    lives in settings (via get_llm(ModelRole.PLANNER)), never in this class.

    Usage:
        planner = Planner()
        plan = planner.plan("What is the default value of --max-pods?")
        # plan.intent == "factual"
        # plan.needs_bm25 == True       (exact flag name in a technical doc)
        # plan.needs_decomposition == False
    """

    def __init__(self) -> None:
        pass

    def plan(self, question: str, llm: Optional[LLM] = None) -> PlannerOutput:
        """
        Classify `question` and return a retrieval strategy plan.

        This method never raises — on any LLM or parsing failure it returns
        a safe hybrid-retrieval plan so the pipeline can always continue.

        Args:
            question: The user's raw research question.
            llm: Optional LLM override.

        Returns:
            PlannerOutput with intent classification and strategy flags.
        """
        llm = llm or get_llm(ModelRole.PLANNER)
        question = question.strip()
        if not question:
            logger.warning("Planner received empty question; returning safe fallback.")
            return _safe_fallback(query="", reason="Empty question received.")

        prompt = build_planner_prompt(question)

        try:
            raw = llm.complete(prompt)
        except Exception as exc:
            logger.error("Planner LLM call failed (%s); returning safe fallback.", exc)
            return _safe_fallback(query=question)

        logger.debug("Planner raw LLM response: %r", raw[:500])

        parsed = parse_json_response(raw)
        if not parsed:
            logger.warning(
                "Planner: could not parse JSON from LLM response; returning safe fallback. "
                "Raw (first 200 chars): %r",
                raw[:200],
            )
            return _safe_fallback(query=question)

        plan = _validate_and_build(parsed, original_question=question)
        logger.info(
            "Planner: intent=%s query=%r needs_decomp=%s needs_hyde=%s "
            "needs_bm25=%s needs_rerank=%s | reason=%r",
            plan.intent,
            plan.query[:80],
            plan.needs_decomposition,
            plan.needs_hyde,
            plan.needs_bm25,
            plan.needs_rerank,
            plan.reason,
        )
        return plan

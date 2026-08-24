"""
app/agents/critic.py

Multi-dimensional answer quality evaluator.

The Critic evaluates the Writer's output on five dimensions:
  1. Completeness  — Does the answer fully address the question?
  2. Relevance     — Is every claim relevant to the question?
  3. Grounding     — Is every claim supported by the context (no hallucinations)?
  4. Evidence use  — Does the answer make good use of the available evidence?
  5. Hallucination — Does the answer assert facts not in the context?

A score >= settings.critic_approval_threshold (default: 6/10) → approved.
When not approved, the Critic provides specific, actionable feedback for
Writer.redraft() to address. This replaces the M5 agentic loop's simple
YES/NO judge with a richer, structured quality gate.

Key design decisions:
  - Uses get_llm(ModelRole.CRITIC) — model name/temperature never appears here.
  - CriticOutput is a typed dataclass consumed by ResearchPipeline.
  - The score in the JSON response cross-validates the approved boolean — the
    score always wins if they contradict (preventing threshold manipulation).
  - Falls back fail-open (approved=True, score=5) on parse failure so a
    formatting error never permanently blocks the pipeline.
  - The Critic evaluates the final synthesized answer, NOT retrieval sufficiency
    (that role belongs to M5's node_judge in strategies/agentic.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

from langchain_core.documents import Document

from app.config import settings
from app.models.llm import LLM, ModelRole, get_llm
from app.utils.helpers import parse_json_response
from app.utils.prompts import build_critic_prompt

if TYPE_CHECKING:
    from app.agents.writer import WriterOutput

logger = logging.getLogger(__name__)

# Cap context fed to the Critic to prevent prompt overflow on local LLMs.
_MAX_CONTEXT_CHARS = 8_000


@dataclass
class CriticOutput:
    """
    Structured quality evaluation from the Critic agent.

    Fields:
        approved:  True if score >= settings.critic_approval_threshold (default 6).
        score:     Overall quality score, integer 0–10.
        issues:    Specific problems identified (empty list when approved).
        feedback:  Actionable rewrite instructions for Writer.redraft().
                   Empty string when approved.
    """
    approved: bool
    score: int
    issues: List[str] = field(default_factory=list)
    feedback: str = ""


def _format_context(documents: List[Document]) -> str:
    """Format documents for the Critic's ground-truth reference section."""
    parts: List[str] = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Source {i}] {source}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def _parse_critic_output(raw: str) -> CriticOutput:
    """
    Parse JSON from Critic LLM response.

    Score cross-validates the approved flag — this prevents the LLM from
    setting approved=True despite a low numeric score (or vice versa).
    Fails open (approved=True) on parse error to avoid blocking the pipeline.
    """
    parsed = parse_json_response(raw)
    if parsed:
        try:
            score = int(parsed.get("score", 5))
            score = max(0, min(10, score))
        except (TypeError, ValueError):
            score = 5

        threshold = settings.critic_approval_threshold
        # Score is the ground truth; the boolean flag is advisory only.
        approved = score >= threshold

        issues = [str(i).strip() for i in parsed.get("issues", []) if str(i).strip()]
        feedback = str(parsed.get("feedback", "")).strip()

        # When approved, clear feedback (it's only for Writer.redraft()).
        if approved:
            feedback = ""

        return CriticOutput(
            approved=approved,
            score=score,
            issues=issues,
            feedback=feedback,
        )

    # Parse failure — fail open so a formatting error doesn't block the pipeline.
    logger.warning(
        "Critic: could not parse JSON from LLM response; failing open (approved=True, score=5). "
        "Raw (first 200 chars): %r",
        raw[:200],
    )
    return CriticOutput(
        approved=True,
        score=5,
        issues=["Critic output could not be parsed; quality unverified."],
        feedback="",
    )


class Critic:
    """
    Evaluates Writer-generated answers on completeness, relevance, grounding,
    evidence quality, and hallucination risk.

    Returns a CriticOutput with a numeric score (0–10) and optional structured
    feedback. ResearchPipeline uses this to decide whether to ask the Writer
    for a revision (Writer.redraft()) or to accept the answer.

    Usage:
        critic = Critic()
        result = critic.evaluate(question, writer_output, documents)
        if not result.approved:
            revised = writer.redraft(question, documents, result.feedback)
    """

    def __init__(self) -> None:
        pass

    def evaluate(
        self,
        question: str,
        writer_output: "WriterOutput",
        documents: List[Document],
        llm: Optional[LLM] = None,
    ) -> CriticOutput:
        """
        Evaluate the Writer's answer against the retrieved context.

        Args:
            question:      The user's original question.
            writer_output: The Writer's structured answer (uses .answer field).
            documents:     The documents that grounded the answer (ground truth).

        Returns:
            CriticOutput with approval decision, score, issues, and feedback.
        """
        if not writer_output.answer.strip():
            logger.warning("Critic.evaluate(): received an empty answer.")
            return CriticOutput(
                approved=False,
                score=0,
                issues=["The answer is empty."],
                feedback=(
                    "Generate a substantive answer using the retrieved context. "
                    "Tag every factual claim with [Source N]."
                ),
            )

        context = _format_context(documents)
        if len(context) > _MAX_CONTEXT_CHARS:
            logger.debug(
                "Critic: context truncated from %d to %d chars.", len(context), _MAX_CONTEXT_CHARS
            )
            context = context[:_MAX_CONTEXT_CHARS] + "\n\n…[context truncated for length]"

        prompt = build_critic_prompt(
            question=question,
            answer=writer_output.answer,
            context=context,
        )

        llm = llm or get_llm(ModelRole.CRITIC)
        try:
            raw = llm.complete(prompt)
        except Exception as exc:
            logger.error("Critic.evaluate() LLM call failed (%s); failing open.", exc)
            return CriticOutput(
                approved=True,
                score=5,
                issues=["Critic LLM call failed; quality could not be verified."],
                feedback="",
            )

        logger.debug("Critic raw (first 300 chars): %r", raw[:300])
        result = _parse_critic_output(raw)

        logger.info(
            "Critic: approved=%s score=%d/10 issues=%s",
            result.approved,
            result.score,
            result.issues or "none",
        )
        return result

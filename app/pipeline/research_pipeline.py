"""
app/pipeline/research_pipeline.py

Agentic research pipeline orchestrator.

End-to-end flow for all non-AGENTIC strategies:
    question
      → [Strategy.PLANNER] Planner.plan()      (classify intent, select strategies)
      → retrieve_from_plan()  OR  retrieve()    (based on strategy arg)
      → Writer.draft()                          (grounded answer + citations)
      → Critic.evaluate()                       (quality gate: score 0-10)
      → [if rejected] Writer.redraft() → Critic.evaluate()   (up to max_writer_retries)
      → PipelineResult

AGENTIC path (Strategy.AGENTIC):
    question
      → agentic.agentic_answer()   (M5 LangGraph: retrieve/judge/reformulate/answer)
      → Critic.evaluate()          (quality gate on the synthesized answer)
      → [if rejected] Writer.redraft() → Critic.evaluate()
      → PipelineResult

Strategy override:
    Passing strategy= explicitly bypasses the Planner and uses that strategy
    directly (backward-compatible with CLI and all M0-M5 modes).
    Passing strategy=Strategy.PLANNER activates the full Planner-driven path.

Dependency injection:
    Planner, Writer, and Critic are injected via __init__ to support testing
    and future composition (e.g., different critics for different document types).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

from langchain_core.documents import Document

from app.agents.critic import Critic, CriticOutput
from app.agents.planner import Planner, PlannerOutput
from app.agents.writer import Writer, WriterOutput
from app.config import settings
from app.models.llm import LLM
from app.rag.retrieve import Strategy, retrieve, retrieve_from_plan
from app.rag.strategies import agentic

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """
    Complete output from a ResearchPipeline.run() call.

    Fields:
        question:          The user's original question.
        answer:            Final answer text with [Source N] inline citations.
        strategy:          Which retrieval strategy was used.
        source_documents:  Retrieved documents that grounded the answer.
        iterations:        Number of retrieve/judge cycles (Strategy.AGENTIC only).
        critic_score:      Critic's quality score 0-10 (None for non-Writer paths).
        critic_approved:   Whether the Critic approved the final answer.
        writer_confidence: Writer's self-assessed confidence 0.0-1.0.
        plan:              PlannerOutput (None unless strategy=Strategy.PLANNER).
    """
    question: str
    answer: str
    strategy: Strategy
    source_documents: List[Document] = field(default_factory=list)
    iterations: Optional[int] = None
    critic_score: Optional[int] = None
    critic_approved: Optional[bool] = None
    writer_confidence: Optional[float] = None
    plan: Optional[Any] = None  # PlannerOutput; Any avoids import-time cycle

    def format_sources(self) -> str:
        """Format source documents as a numbered list for display."""
        lines: List[str] = []
        for i, doc in enumerate(self.source_documents, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            page_str = f" (page {page})" if page is not None else ""
            rerank_score = doc.metadata.get("rerank_score")
            score_str = f" [rerank={rerank_score:.3f}]" if rerank_score is not None else ""
            lines.append(f"[{i}] {source}{page_str}{score_str}")
        return "\n".join(lines)


class ResearchPipeline:
    """
    Agentic research pipeline with Planner → Retrieval → Writer → Critic loop.

    Usage:
        pipeline = ResearchPipeline()

        # Use Planner to select strategies automatically:
        result = pipeline.run(question, strategy=Strategy.PLANNER)

        # Override to a specific strategy (backward-compatible):
        result = pipeline.run(question, strategy=Strategy.HYBRID)
        result = pipeline.run(question, strategy=Strategy.AGENTIC)

        # CLI default (same as current behavior):
        result = pipeline.run(question)  # Strategy.HYBRID

    Dependency injection example (for testing):
        pipeline = ResearchPipeline(
            planner=MockPlanner(),
            writer=MockWriter(),
            critic=MockCritic(),
        )
    """

    def __init__(
        self,
        planner: Optional[Planner] = None,
        writer: Optional[Writer] = None,
        critic: Optional[Critic] = None,
        llm: Optional[LLM] = None,
    ) -> None:
        self.planner = planner or Planner()
        self.writer = writer or Writer()
        self.critic = critic or Critic()
        # _llm is the legacy default LLM, used only for the AGENTIC path
        # (agentic.agentic_answer accepts an optional llm parameter).
        self._llm = llm or LLM()

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _writer_critic_loop(
        self,
        question: str,
        documents: List[Document],
        initial_feedback: Optional[str] = None,
        on_token: Optional[Callable[[str], None]] = None,
        on_clear: Optional[Callable[[], None]] = None,
    ) -> Tuple[WriterOutput, CriticOutput]:
        """
        Run the Writer → Critic feedback loop up to max_writer_retries.

        Args:
            question:         User's original question.
            documents:        Retrieved documents (not re-retrieved during loop).
            initial_feedback: If set, the first Writer call uses redraft()
                              instead of draft() — used when the agentic path
                              needs Writer to improve on its own synthesized answer.
            on_token:         Callback for streaming tokens.
            on_clear:         Callback to signal clearing the stream buffer.

        Returns:
            (final WriterOutput, final CriticOutput) after all loop iterations.
        """
        if initial_feedback:
            writer_output = self.writer.stream_redraft(question, documents, initial_feedback, on_token=on_token)
        else:
            writer_output = self.writer.stream_draft(question, documents, on_token=on_token)

        critic_output = self.critic.evaluate(question, writer_output, documents)

        for attempt in range(settings.max_writer_retries):
            if critic_output.approved:
                logger.info(
                    "Critic approved on attempt %d (score=%d/10).",
                    attempt + 1 if initial_feedback else attempt,
                    critic_output.score,
                )
                break

            logger.info(
                "Critic rejected (score=%d/10, attempt %d/%d). Issues: %s",
                critic_output.score,
                attempt + 1,
                settings.max_writer_retries,
                critic_output.issues,
            )
            if on_clear:
                on_clear()
            writer_output = self.writer.stream_redraft(
                question, documents, critic_output.feedback, on_token=on_token
            )
            critic_output = self.critic.evaluate(question, writer_output, documents)

        if not critic_output.approved:
            logger.warning(
                "Answer not approved after %d retries (final score=%d/10). "
                "Using best available answer.",
                settings.max_writer_retries,
                critic_output.score,
            )

        return writer_output, critic_output

    # ------------------------------------------------------------------ #
    # Public entrypoint                                                    #
    # ------------------------------------------------------------------ #

    def run(
        self,
        question: str,
        strategy: Strategy = Strategy.HYBRID,
        top_k: Optional[int] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        on_clear: Optional[Callable[[], None]] = None,
    ) -> PipelineResult:
        """
        Execute the full agentic pipeline for `question`.

        Args:
            question: The user's research question.
            strategy: Retrieval strategy. Strategy.PLANNER activates the
                      Planner-driven routing path; all other values use
                      their respective retrieval strategies directly.
            top_k:    Override final document count; None = strategy default.
            on_status: Optional callback(stage, message) for live progress
                       reporting. Called at each major pipeline step.

        Returns:
            PipelineResult with answer, sources, and quality metadata.
        """
        def _status(stage: str, message: str) -> None:
            if on_status:
                on_status(stage, message)

        plan: Optional[PlannerOutput] = None
        documents: List[Document] = []

        # ---------------------------------------------------------------- #
        # Path A: AGENTIC — M5 LangGraph loop handles its own synthesis.   #
        # The Critic still evaluates the final answer; Writer revises if    #
        # the score is below threshold.                                     #
        # ---------------------------------------------------------------- #
        if strategy == Strategy.AGENTIC:
            _status("retrieving", "Running agentic retrieval loop...")
            logger.info("Running M5 agentic loop for question: %r", question[:80])
            agentic_result = agentic.agentic_answer(question, llm=self._llm)
            documents = agentic_result["contexts"]

            # Wrap the agentic answer in WriterOutput for uniform Critic evaluation.
            agentic_writer_output = WriterOutput(
                answer=agentic_result["answer"],
                sources=[
                    doc.metadata.get("source", "unknown") for doc in documents
                ],
                confidence=0.75,  # agentic is self-correcting; start optimistic
            )

            _status("evaluating", "Evaluating answer quality...")
            critic_output = self.critic.evaluate(
                question, agentic_writer_output, documents
            )

            if not critic_output.approved:
                # Agentic answer quality below threshold — let the Writer revise.
                _status("revising", "Improving answer based on feedback...")
                logger.info(
                    "Agentic answer rejected by Critic (score=%d). Requesting revision.",
                    critic_output.score,
                )
                writer_output, critic_output = self._writer_critic_loop(
                    question, documents, initial_feedback=critic_output.feedback, on_token=on_token, on_clear=on_clear
                )
            else:
                writer_output = agentic_writer_output

            return PipelineResult(
                question=question,
                answer=writer_output.answer,
                strategy=strategy,
                source_documents=documents,
                iterations=agentic_result["iterations"],
                critic_score=critic_output.score,
                critic_approved=critic_output.approved,
                writer_confidence=writer_output.confidence,
                plan=None,
            )

        # ---------------------------------------------------------------- #
        # Path B: PLANNER — full Planner-driven multi-strategy routing.    #
        # ---------------------------------------------------------------- #
        if strategy == Strategy.PLANNER:
            _status("planning", "Analyzing your question...")
            plan = self.planner.plan(question)
            logger.info(
                "Planner selected: intent=%s bm25=%s hyde=%s decomp=%s rerank=%s | %r",
                plan.intent,
                plan.needs_bm25,
                plan.needs_hyde,
                plan.needs_decomposition,
                plan.needs_rerank,
                plan.reason,
            )
            _status("retrieving", "Searching knowledge base...")
            documents = retrieve_from_plan(plan, question, top_k=top_k)

        # ---------------------------------------------------------------- #
        # Path C: Explicit strategy override (M0–M4, backward-compatible). #
        # ---------------------------------------------------------------- #
        else:
            _status("retrieving", "Searching knowledge base...")
            documents = retrieve(question, strategy=strategy, top_k=top_k)

        # ---------------------------------------------------------------- #
        # Empty result guard                                                #
        # ---------------------------------------------------------------- #
        if not documents:
            logger.warning("No documents retrieved for question: %r", question[:80])
            return PipelineResult(
                question=question,
                answer=(
                    "I couldn't find any relevant context in the knowledge base "
                    "to answer this question. Please try rephrasing or check that "
                    "the relevant documents have been ingested."
                ),
                strategy=strategy,
                source_documents=[],
                critic_score=0,
                critic_approved=False,
                writer_confidence=0.0,
                plan=plan,
            )

        # ---------------------------------------------------------------- #
        # Writer → Critic loop (all non-AGENTIC paths)                     #
        # ---------------------------------------------------------------- #
        _status("writing", "Synthesizing answer...")
        writer_output, critic_output = self._writer_critic_loop(
            question, documents, on_token=on_token, on_clear=on_clear
        )

        return PipelineResult(
            question=question,
            answer=writer_output.answer,
            strategy=strategy,
            source_documents=documents,
            critic_score=critic_output.score,
            critic_approved=critic_output.approved,
            writer_confidence=writer_output.confidence,
            plan=plan,
        )

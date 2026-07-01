"""
app/rag/retrieve.py

Retrieval router and plan-driven orchestrator.

Two entrypoints:

1. retrieve(query, strategy, top_k)
   Single-strategy dispatch — the original entrypoint used by the CLI and
   backward-compatible pipelines. Covers Strategy.NAIVE through .AGENTIC.

2. retrieve_from_plan(plan, question, top_k)
   Multi-strategy orchestrator driven by a PlannerOutput. Composes retrieval
   strategies based on the Planner's flags, merges and deduplicates all
   candidate pools, and applies a single cross-encoder rerank at the end.
   Used by ResearchPipeline when strategy=Strategy.PLANNER.

Strategy composition in retrieve_from_plan:
    Base (always):      dense retrieval (FAISS similarity search)
    + needs_bm25:       full hybrid (dense + BM25 + RRF), replaces dense-only base
    + needs_hyde:       HyDE retrieval (hypothetical-answer embedding) appended
    + needs_decomposition: per-sub-question retrieval appended
    All merged → deduplicated → cross-encoder reranked (if needs_rerank).

Routing table for retrieve():
    Strategy.NAIVE       → naive dense similarity_search (M0 baseline)
    Strategy.HYBRID      → dense + BM25 + RRF + rerank  (M2, most traffic)
    Strategy.CONTEXTUAL  → hybrid over contextualized chunks (M3)
    Strategy.DECOMPOSITION → LLM decomposition + per-sub-question retrieval (M4)
    Strategy.HYDE        → hypothetical-document embedding retrieval (M4)
    Strategy.AGENTIC     → LangGraph judge/reformulate/answer loop (M5)
    Strategy.PLANNER     → handled in ResearchPipeline (delegates to retrieve_from_plan)
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING, List, Optional

from langchain_core.documents import Document

from app.config import settings
from app.rag.strategies import agentic, contextual, decomposition, hybrid

if TYPE_CHECKING:
    from app.rag.planner import PlannerOutput

logger = logging.getLogger(__name__)


class Strategy(str, Enum):
    NAIVE = "naive"              # M0 — plain dense similarity_search, no fusion/rerank
    HYBRID = "hybrid"            # M2 — dense + BM25 + RRF + cross-encoder rerank
    CONTEXTUAL = "contextual"    # M3 — hybrid over contextualized chunks
    DECOMPOSITION = "decomposition"  # M4 — LLM decomposition + per-sub-question retrieval
    HYDE = "hyde"                # M4 — hypothetical-document-embedding retrieval
    AGENTIC = "agentic"          # M5 — LangGraph retrieve/judge/reformulate loop
    PLANNER = "planner"          # Agentic — full Planner-driven multi-strategy routing


def naive_search(query: str, k: int = 3) -> List[Document]:
    """
    M0 baseline kept for comparison/benchmarking.
    Plain FAISS similarity_search, no BM25, no RRF, no rerank.
    """
    from app.rag.vectorstore import get_vectorstore

    store = get_vectorstore()
    return store.similarity_search(query, k=k)


def retrieve(
    query: str,
    strategy: Strategy = Strategy.HYBRID,
    top_k: Optional[int] = None,
) -> List[Document]:
    """
    Single-strategy retrieval dispatch.

    Covers all strategies EXCEPT Strategy.PLANNER (which is handled upstream
    in ResearchPipeline.run() by delegating to retrieve_from_plan).

    Args:
        query:    User query string.
        strategy: Which retrieval strategy to use.
        top_k:    Override final document count; None = strategy default.

    Returns:
        List of retrieved Documents, strategy-specific ordering.
    """
    logger.info("retrieve(): strategy=%s query=%r", strategy, query[:80])

    if strategy == Strategy.NAIVE:
        return naive_search(query, k=top_k or 3)

    if strategy == Strategy.HYBRID:
        return hybrid.hybrid_search(query, rerank_k=top_k)

    if strategy == Strategy.CONTEXTUAL:
        return contextual.contextual_search(query, rerank_k=top_k)

    if strategy == Strategy.DECOMPOSITION:
        return decomposition.decomposition_search(query, rerank_k=top_k)

    if strategy == Strategy.HYDE:
        from app.rag.strategies.hyde import hyde_search
        return hyde_search(query, rerank_k=top_k)

    if strategy == Strategy.AGENTIC:
        return agentic.agentic_search(query)

    if strategy == Strategy.PLANNER:
        raise ValueError(
            "Strategy.PLANNER must be handled by ResearchPipeline (calls retrieve_from_plan). "
            "Do not pass it to retrieve() directly."
        )

    raise ValueError(f"Unknown retrieval strategy: {strategy!r}")


def retrieve_from_plan(
    plan: "PlannerOutput",  # type: ignore[name-defined]  # forward ref — avoids runtime import
    question: str,
    top_k: Optional[int] = None,
) -> List[Document]:
    """
    Multi-strategy retrieval orchestrated by a Planner's output.

    Composes strategies based on plan flags, merges all candidate pools,
    deduplicates, and applies a single final cross-encoder rerank. This
    "widen then narrow" approach gives better recall than any single
    strategy while keeping reranking cost bounded.

    Strategy composition:
        Base (always):       If needs_bm25, runs full hybrid (dense+BM25+RRF).
                             Otherwise runs dense-only.
        + needs_hyde:        Adds HyDE retrieval (answer-space embedding).
        + needs_decomposition: Adds per-sub-question retrieval.
        All pools merged → deduplicated → reranked (if needs_rerank).

    Args:
        plan:     PlannerOutput from Planner.plan(question).
        question: The user's original question (used for HyDE/decomp and rerank).
        top_k:    Override final document count; None = settings.rerank_top_k.

    Returns:
        Merged, deduplicated, and optionally reranked documents.
    """
    # Import here to avoid circular imports (agents.planner → models → config,
    # none of which import from rag.retrieve; but explicit is clearer).
    from app.agents.planner import PlannerOutput  # noqa: F401 — for runtime isinstance
    from app.rag import reranker
    from app.rag.strategies.dense import dense_search
    from app.rag.strategies.hyde import hyde_search
    from app.utils.helpers import dedupe_documents

    search_query = plan.query or question
    all_candidates: List[Document] = []

    # ------------------------------------------------------------------ #
    # Step 1: Base retrieval                                               #
    # ------------------------------------------------------------------ #
    if plan.needs_bm25:
        # Full hybrid (dense + BM25 + RRF). Internal rerank is disabled
        # so we don't pay for cross-encoder N times — we rerank once at end.
        base_docs = hybrid.hybrid_search(
            search_query,
            rerank_k=settings.dense_top_k,
            use_reranker=False,
        )
        logger.debug(
            "retrieve_from_plan: hybrid (bm25=on) -> %d candidates", len(base_docs)
        )
    else:
        base_docs = dense_search(search_query, k=settings.dense_top_k)
        logger.debug(
            "retrieve_from_plan: dense-only -> %d candidates", len(base_docs)
        )
    all_candidates.extend(base_docs)

    # ------------------------------------------------------------------ #
    # Step 2: HyDE augmentation (retrieves in "answer space")             #
    # ------------------------------------------------------------------ #
    if plan.needs_hyde:
        hyde_docs = hyde_search(
            question,          # use original question for hypothetical generation
            use_reranker=False,
            rerank_k=settings.dense_top_k,
        )
        logger.debug(
            "retrieve_from_plan: hyde -> %d additional candidates", len(hyde_docs)
        )
        all_candidates.extend(hyde_docs)

    # ------------------------------------------------------------------ #
    # Step 3: Decomposition augmentation (per-sub-question retrieval)     #
    # ------------------------------------------------------------------ #
    if plan.needs_decomposition:
        decomp_docs = decomposition.decomposition_search(
            question,
            use_reranker=False,
            rerank_k=settings.dense_top_k,
        )
        logger.debug(
            "retrieve_from_plan: decomposition -> %d additional candidates",
            len(decomp_docs),
        )
        all_candidates.extend(decomp_docs)

    # ------------------------------------------------------------------ #
    # Step 4: Merge + dedup across all candidate pools                    #
    # ------------------------------------------------------------------ #
    merged = dedupe_documents(all_candidates)
    final_k = top_k or settings.rerank_top_k

    logger.info(
        "retrieve_from_plan: intent=%s | %d raw candidates -> %d after dedup | "
        "needs_rerank=%s",
        plan.intent,
        len(all_candidates),
        len(merged),
        plan.needs_rerank,
    )

    if not merged:
        return []

    # ------------------------------------------------------------------ #
    # Step 5: Single final rerank across all candidates                   #
    # ------------------------------------------------------------------ #
    if plan.needs_rerank:
        return reranker.rerank(question, merged, top_k=final_k)

    return merged[:final_k]

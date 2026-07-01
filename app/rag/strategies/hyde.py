"""
app/rag/strategies/hyde.py

M4 — HyDE (Hypothetical Document Embeddings) retrieval.

Extracted from decomposition.py so it is a standalone, independently
importable strategy that retrieve_from_plan() can call without also
pulling in the decomposition logic.

THE PROBLEM THIS SOLVES:
    Questions are written in "question space" (interrogative, abstract).
    Documents are written in "answer space" (declarative, concrete).
    Embedding a question and embedding a typical answer to that question
    produce vectors that point in similar but not identical directions.
    HyDE closes this gap: ask the LLM for a plausible 3-sentence answer
    (even if invented), embed THAT, and retrieve the documents that are
    closest to the hypothetical answer's embedding.

    The hypothetical answer is NEVER shown to the user and is NEVER used
    to generate the final answer — it is only an embedding target.

hyde_search(question) -> List[Document] is the public entrypoint.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.documents import Document

from app.models.llm import LLM
from app.utils.prompts import build_hyde_prompt

logger = logging.getLogger(__name__)

# Mirrors the reference's max_tokens=200 for the hypothetical-answer call.
_HYDE_MAX_TOKENS = 200


def hyde_search(
    question: str,
    llm: Optional[LLM] = None,
    rerank_k: Optional[int] = None,
    use_reranker: bool = True,
) -> List[Document]:
    """
    HyDE retrieval: generate a plausible hypothetical answer, embed it,
    and retrieve the documents nearest to that embedding.

    Ported from the reference's hyde_retrieve():
        hypo = generate hypothetical 3-sentence answer
        return retriever.retrieve(hypo)

    Args:
        question:    The user's original question (used only to generate the
                     hypothetical answer, NOT as the embedding query).
        llm:         LLM instance to use; defaults to a standard LLM().
        rerank_k:    Final number of documents to return after the hybrid
                     pipeline (passed through to hybrid_search).
        use_reranker: Whether to cross-encoder rerank inside hybrid_search.
                     Set False when retrieve_from_plan() will rerank once at
                     the end across all merged candidates.

    Returns:
        List of Documents retrieved via the hypothetical-answer embedding.
    """
    # Import here to avoid a module-level circular dependency:
    # hyde -> hybrid -> dense/bm25 (all fine), but we want the import
    # chain to be explicit and lazy for strategies that don't use HyDE.
    from app.rag.strategies import hybrid

    llm = llm or LLM()
    prompt = build_hyde_prompt(question)

    hypothetical_answer = llm.complete(
        prompt,
        system_prompt="You write plausible, documentation-style hypothetical answers.",
        temperature=0.0,
        max_tokens=_HYDE_MAX_TOKENS,
    ).strip()

    logger.info(
        "HyDE hypothetical answer (embedding target, not shown to user): %r",
        hypothetical_answer[:200],
    )

    return hybrid.hybrid_search(
        hypothetical_answer,
        rerank_k=rerank_k,
        use_reranker=use_reranker,
    )

"""
app/rag/strategies/hybrid.py

M2 — Hybrid Retrieval

LangChain/FAISS port of the reference project's m2_hybrid.py
`HybridRerankRetriever._retrieve()`:

    query  ┐
           ├──► Dense top-20  ─┐
           │   (semantic match) │
           │                    │
           ├──► BM25 top-20    ─┼──► RRF fuse  ──►  Cross-encoder rerank ──► top-5
           │   (lexical match)  │   (rank-only,     (joint scoring of
           ┘                    │    bias-free      query+chunk pairs;
                                 ┘    fusion)        slow but accurate)

Wide-then-narrow, exactly as in the reference: retrieve 20 candidates from
each retriever (cheap), fuse to unique candidates, rerank those (expensive
but bounded), keep top-5.

hybrid_search(query) is the public entrypoint other strategies
(contextual, decomposition, agentic) and the router build on top of —
just like the reference's `retriever`/`engine` get reused by M3/M4/M5.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.documents import Document

from app.config import settings
from app.rag import reranker
from app.rag.strategies.bm25 import sparse_search
from app.rag.strategies.dense import dense_search
from app.utils.helpers import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

# Re-export so callers that previously imported dense_search / sparse_search
# directly from this module continue to work without changes.
__all__ = ["dense_search", "sparse_search", "hybrid_search", "fused_list_empty_guard"]


def hybrid_search(
    query: str,
    dense_k: Optional[int] = None,
    bm25_k: Optional[int] = None,
    rerank_k: Optional[int] = None,
    use_reranker: bool = True,
) -> List[Document]:
    """
    Full M2 pipeline: dense + BM25 -> RRF fusion -> cross-encoder rerank.

    Direct port of `HybridRerankRetriever._retrieve()`:
        d = self.dense.retrieve(qb)
        b = self.bm25.retrieve(qb)
        fused = rrf_fuse([d, b])[: self.fuse_top_k]
        pairs = [[qb.query_str, n.get_content()] for n in fused]
        rerank_scores = self.reranker.predict(pairs)
        ranked = sorted(zip(rerank_scores, fused), key=lambda x: -x[0])
        return ranked[: self.final_top_k]

    Args:
        query: user query string.
        dense_k: how many dense candidates to pull (default settings.dense_top_k).
        bm25_k: how many BM25 candidates to pull (default settings.bm25_top_k).
        rerank_k: final number of documents to return after reranking
            (default settings.rerank_top_k).
        use_reranker: if False, skip the cross-encoder step and just return
            the RRF-fused list truncated to rerank_k. Used by M4/M5 when
            they want to rerank once at the end (against the original
            question) instead of once per sub-query/iteration — mirrors
            the reference's M4 decompose_query, which retrieves per
            sub-question first and reranks only once at the end.
    """
    if not fused_list_empty_guard(query):
        return []

    dense_results = dense_search(query, k=dense_k)
    bm25_results = sparse_search(query, k=bm25_k)

    logger.debug(
        "hybrid_search: dense=%d bm25=%d for query=%r",
        len(dense_results),
        len(bm25_results),
        query,
    )

    fused = reciprocal_rank_fusion(
        [dense_results, bm25_results],
        k=settings.rrf_k,
        top_n=max(dense_k or settings.dense_top_k, bm25_k or settings.bm25_top_k),
    )

    if not fused:
        return []

    if not use_reranker:
        return fused[: (rerank_k or settings.rerank_top_k)]

    return reranker.rerank(query, fused, top_k=rerank_k)


def fused_list_empty_guard(query: str) -> bool:
    """Tiny guard so an empty/whitespace-only query short-circuits cleanly
    instead of hitting FAISS/BM25 with garbage input."""
    return bool(query and query.strip())

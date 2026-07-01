"""
app/rag/strategies/bm25.py

M2 — Sparse (BM25) retrieval.

Extracted from hybrid.py so it can be:
  - Used independently by retrieve_from_plan() when dense-only is not enough.
  - Imported cleanly by hybrid.py without circular dependencies.
  - Tested in isolation.

sparse_search(query, k) is the only public symbol.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.documents import Document

from app.config import settings
from app.rag import bm25_index

logger = logging.getLogger(__name__)


def sparse_search(query: str, k: Optional[int] = None) -> List[Document]:
    """
    Sparse keyword retrieval using BM25Okapi over the persisted BM25 index.

    Equivalent to the reference project's:
        BM25Retriever.from_defaults(nodes=all_nodes, similarity_top_k=20)

    Stamps `bm25_score` into each document's metadata for debugging and
    RRF-score visibility.

    Args:
        query: Raw query string (not embedded; BM25 tokenizes it internally).
        k:     Number of candidates to return (default: settings.bm25_top_k).

    Returns:
        List of Documents sorted by BM25 score descending, with `bm25_score`
        added to metadata. Documents scoring <= 0 are excluded.
    """
    k = k or settings.bm25_top_k
    index = bm25_index.get_bm25_index()
    results = index.search(query, k=k)

    logger.debug("sparse_search: %d results for query=%r", len(results), query[:60])
    return results

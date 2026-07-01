"""
app/rag/strategies/dense.py

M0 / M2 — Dense (FAISS) vector retrieval.

Extracted from hybrid.py so it can be:
  - Used independently by retrieve_from_plan() when BM25 is not needed.
  - Imported cleanly by hybrid.py without circular dependencies.
  - Tested in isolation.

dense_search(query, k) is the only public symbol.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.documents import Document

from app.config import settings
from app.rag import vectorstore

logger = logging.getLogger(__name__)


def dense_search(query: str, k: Optional[int] = None) -> List[Document]:
    """
    Dense semantic retrieval over the FAISS index.

    Equivalent to the reference project's:
        VectorIndexRetriever(index=naive_index, similarity_top_k=20)

    Stamps `dense_rank` (0 = best) into each document's metadata so
    downstream RRF fusion can read it without re-sorting.

    Args:
        query: User query or hypothetical answer string to embed and search.
        k:     Number of candidates to return (default: settings.dense_top_k).

    Returns:
        List of Documents sorted by cosine similarity descending, with
        `dense_rank` added to metadata.
    """
    k = k or settings.dense_top_k
    store = vectorstore.get_vectorstore()
    results = store.similarity_search(query, k=k)

    for rank, doc in enumerate(results):
        doc.metadata = {**doc.metadata, "dense_rank": rank}

    logger.debug("dense_search: %d results for query=%r", len(results), query[:60])
    return results

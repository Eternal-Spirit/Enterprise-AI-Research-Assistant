"""
app/rag/reranker.py

Cross-encoder reranking using BAAI/bge-reranker-base, run locally via
sentence-transformers — the exact model and library the reference project
uses (`CrossEncoder(RERANK_MODEL, max_length=512)` in m2_hybrid.py). This
model is downloaded once from HuggingFace and then runs entirely on-device
(CPU or GPU) — no API calls, no cloud provider. The reranker is not an LLM
call at all, just a local cross-encoder, so it's fully consistent with the
"LM Studio + local-only" constraint.
"""

from __future__ import annotations

import logging
import threading
from typing import List, Optional

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_cached_model: Optional[CrossEncoder] = None


def get_reranker_model() -> CrossEncoder:
    """Lazily load and cache the cross-encoder model in-process.

    First load: ~280MB download from HuggingFace, ~1 min. After that it's
    cached at ~/.cache/huggingface/ and loads in seconds — same behavior
    as the reference project's reranker load.
    """
    global _cached_model

    with _lock:
        if _cached_model is None:
            logger.info(
                "Loading cross-encoder reranker '%s' on device '%s'...",
                settings.reranker_model,
                settings.reranker_device,
            )
            _cached_model = CrossEncoder(
                settings.reranker_model,
                max_length=settings.reranker_max_length,
                device=settings.reranker_device,
            )
        return _cached_model


def rerank(
    query: str,
    documents: List[Document],
    top_k: Optional[int] = None,
) -> List[Document]:
    """
    Score (query, document) pairs with the cross-encoder and return the
    top_k documents sorted best-first — the LangChain-Document equivalent
    of the reference's:

        pairs = [[qb.query_str, n.get_content()] for n in fused]
        rerank_scores = reranker.predict(pairs)
        ranked = sorted(zip(rerank_scores, fused), key=lambda x: -x[0])

    Falls back gracefully to an empty list if there's nothing to score.
    """
    if not documents:
        return []

    top_k = top_k or settings.rerank_top_k
    model = get_reranker_model()

    pairs = [[query, doc.page_content] for doc in documents]
    scores = model.predict(pairs)

    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda pair: pair[1], reverse=True)

    reranked: List[Document] = []
    for doc, score in scored_docs[:top_k]:
        doc.metadata = {**doc.metadata, "rerank_score": float(score)}
        reranked.append(doc)

    return reranked

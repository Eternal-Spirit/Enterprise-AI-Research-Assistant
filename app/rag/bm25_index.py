"""
app/rag/bm25_index.py

BM25 sparse retrieval, the rank_bm25-based equivalent of the reference
project's `BM25Retriever.from_defaults(nodes=all_nodes, similarity_top_k=20)`.

Built and pickled at ingest time, loaded once and cached in-process at
query time — BM25 over thousands of chunks isn't free to re-tokenize on
every query, the same reasoning that motivates the FAISS in-process cache.
"""

from __future__ import annotations

import logging
import pickle
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_cached_index: Optional["BM25Index"] = None

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class BM25Index:
    bm25: BM25Okapi
    documents: List[Document]

    def search(self, query: str, k: int = 20) -> List[Document]:
        """Returns up to k documents, best first, score stamped into metadata."""
        if not self.documents:
            return []
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: List[Document] = []
        for i in ranked_idx[:k]:
            if scores[i] <= 0:
                continue
            doc = self.documents[i]
            doc.metadata = {**doc.metadata, "bm25_score": float(scores[i])}
            results.append(doc)
        return results


def build_bm25_index(documents: List[Document]) -> BM25Index:
    logger.info("Building BM25 index over %d documents...", len(documents))
    tokenized_corpus = [_tokenize(doc.page_content) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    return BM25Index(bm25=bm25, documents=documents)


def save_bm25_index(index: BM25Index, path: Optional[Path] = None) -> None:
    path = path or settings.bm25_index_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)
    logger.info("Saved BM25 index to %s", path)


def load_bm25_index(path: Optional[Path] = None, force_reload: bool = False) -> BM25Index:
    global _cached_index

    with _lock:
        if _cached_index is not None and not force_reload:
            return _cached_index

        path = path or settings.bm25_index_path
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Could not find BM25 index at '{path}'. Have you run ingestion yet?"
            )

        logger.info("Loading BM25 index from %s ...", path)
        with open(path, "rb") as f:
            index: BM25Index = pickle.load(f)

        _cached_index = index
        return index


def get_bm25_index() -> BM25Index:
    return load_bm25_index()


def invalidate_cache() -> None:
    global _cached_index
    with _lock:
        _cached_index = None

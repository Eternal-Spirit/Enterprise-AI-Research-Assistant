"""
app/rag/vectorstore.py

Manages the FAISS vector store lifecycle: build, save, and load.

In the reference project this role is played by LlamaIndex's in-memory
`VectorStoreIndex` (rebuilt fresh every script run, since their corpus is
small and HF embeddings are local/fast). Here we use a persisted FAISS
index on disk instead — closer to the original project's `D:\research-
assistant\vectorstore` setup — and add an in-process cache so a long-
running server doesn't call FAISS.load_local() on every single query.
"""

from __future__ import annotations

import logging
import threading
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.config import settings
from app.models.embeddings import get_embeddings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_cached_vectorstore: Optional[FAISS] = None


def build_vectorstore(documents: List[Document]) -> FAISS:
    """Build a fresh FAISS index from documents (used during ingest)."""
    if not documents:
        raise ValueError("Cannot build a vector store from zero documents.")

    logger.info("Building FAISS index from %d documents...", len(documents))
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS, path=None) -> None:
    path = path or settings.vectorstore_dir
    path = str(path)
    vectorstore.save_local(path)
    logger.info("Saved FAISS index to %s", path)


def load_vectorstore(path=None, force_reload: bool = False) -> FAISS:
    """
    Load FAISS from disk into the in-process cache.

    Set force_reload=True after re-ingesting data so the running process
    picks up the new index instead of serving the stale cached one.
    """
    global _cached_vectorstore

    with _lock:
        if _cached_vectorstore is not None and not force_reload:
            return _cached_vectorstore

        path = str(path or settings.vectorstore_dir)
        embeddings = get_embeddings()

        logger.info("Loading FAISS index from %s ...", path)
        try:
            vectorstore = FAISS.load_local(
                path,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as e:
            raise FileNotFoundError(
                f"Could not load FAISS index from '{path}'. "
                f"Have you run ingestion yet? Original error: {e}"
            ) from e

        _cached_vectorstore = vectorstore
        return vectorstore


def get_vectorstore() -> FAISS:
    """Process-wide cached accessor. This is what retrieval code should call."""
    return load_vectorstore()


def invalidate_cache() -> None:
    """Call after re-ingestion to force the next get_vectorstore() to reload."""
    global _cached_vectorstore
    with _lock:
        _cached_vectorstore = None

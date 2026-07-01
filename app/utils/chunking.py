"""
app/utils/chunking.py

Shared chunking utilities. Plays the same role as the reference project's
`SentenceSplitter(chunk_size=512, chunk_overlap=50)` — ONE splitter config,
reused by every module (M0 naive, M2 hybrid's BM25 corpus, M3's
contextualization input) so chunk boundaries are consistent everywhere and
only the contextual layer (M3) adds a prepended context string on top.

Per the original project spec we use LangChain's
RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150) rather
than a token-based sentence splitter, since chunk_size/overlap here are
character-based config values pulled from app.config.settings.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def split_documents(documents: List[Document]) -> List[Document]:
    """Split loaded page-level Documents into chunk-level Documents."""
    splitter = get_text_splitter()
    chunks = splitter.split_documents(documents)

    # Stamp a stable chunk_id onto metadata so downstream caches/indices
    # (BM25, contextual chunk cache, RRF fusion) can reference chunks
    # unambiguously — this is the LangChain/FAISS equivalent of LlamaIndex's
    # auto-generated `node_id`.
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk.metadata.get("chunk_id", str(i))

    return chunks

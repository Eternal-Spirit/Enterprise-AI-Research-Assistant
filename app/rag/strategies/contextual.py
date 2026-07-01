"""
app/rag/strategies/contextual.py

M3 — Contextual Retrieval (Anthropic-style)

LangChain/LM-Studio port of the reference project's m3_contextual.py:
`contextualize_one()` + `build_or_load_ctx_chunks()`.

THE PROBLEM THIS SOLVES (same as reference):
    Chunking severs context. A chunk may answer the question perfectly but
    never use the term the question (or the embedding/BM25 search) latches
    onto, because that term only appears earlier in the parent document.
    Neither dense nor BM25 retrieval can find an orphaned chunk like that,
    and M2's hybrid+rerank can't fix it either — the chunk never enters the
    candidate set in the first place.

THE FIX:
    For each chunk, ask the LLM (via LM Studio, not OpenRouter) to write a
    short blurb situating it inside its parent document, then prepend that
    blurb to the chunk BEFORE embedding/indexing.

CACHING (ported from CTX_NODES_CACHE):
    Results are cached to disk (cache/contextual_chunks.json) keyed by
    content hash. Re-ingestion only calls the LLM for chunks whose text
    actually changed — mirrors the reference's
    "Cache hit: skip the expensive part entirely" behavior, just keyed by
    chunk-content hash instead of a single whole-corpus cache file.

contextual_search(query) is identical in mechanics to hybrid_search — the
difference lives entirely in WHAT was indexed (contextualized chunks vs.
raw chunks), exactly as in the reference, where M3's engine is just
M2's hybrid+rerank pipeline rebuilt over `ctx_nodes` instead of plain nodes.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Dict, List, Optional

from langchain_core.documents import Document
from tqdm import tqdm

from app.config import settings
from app.models.llm import LLM
from app.rag.strategies import hybrid
from app.utils.helpers import load_json, save_json, truncate
from app.utils.prompts import build_contextual_chunk_prompt

logger = logging.getLogger(__name__)

# Cap how much of the whole document we pass back to the LLM as context.
# The reference caps at doc_text[:8000]; we use the same figure (slightly
# under, to leave headroom for the chunk + instructions in the prompt).
MAX_DOCUMENT_CHARS_FOR_CONTEXT = 8000

# Mirrors the reference's max_tokens=120 for the context-generation call
# ("1-2 sentences fits comfortably").
CONTEXT_MAX_TOKENS = 120


def _chunk_hash(chunk: Document) -> str:
    """Content-based hash so the cache is invalidated only when a chunk's
    actual text changes (not merely when chunk_id numbering shifts)."""
    return hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()


def _group_chunks_by_source(chunks: List[Document]) -> Dict[str, List[Document]]:
    grouped: Dict[str, List[Document]] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        grouped.setdefault(source, []).append(chunk)
    return grouped


def contextualize_one(
    llm: LLM,
    whole_document: str,
    chunk_content: str,
) -> str:
    """
    Generate one context blurb for one chunk via LM Studio.

    Direct port of the reference's `contextualize_one()`. On error: returns
    an empty string and logs a warning — the chunk still gets indexed
    without the context boost (graceful degradation), exactly as in the
    reference ("Better than crashing 600 chunks in").
    """
    try:
        prompt = build_contextual_chunk_prompt(
            whole_document=truncate(whole_document, MAX_DOCUMENT_CHARS_FOR_CONTEXT),
            chunk_content=chunk_content,
        )
        return llm.complete(
            prompt,
            system_prompt="You write concise, factual situating context for document chunks.",
            temperature=0.0,
            max_tokens=CONTEXT_MAX_TOKENS,
        ).strip()
    except Exception as e:
        logger.warning("contextualize failed (%s); using empty context", type(e).__name__)
        return ""


def generate_contextual_chunks(
    chunks: List[Document],
    full_documents_by_source: Dict[str, str],
    llm: Optional[LLM] = None,
    cache_path=None,
) -> List[Document]:
    """
    For each chunk, ask the LLM to write a short situating context, then
    prepend it to the chunk text. Mirrors `build_or_load_ctx_chunks()`,
    but checks the cache per-chunk (by content hash) rather than as one
    all-or-nothing file, so partial re-ingests don't re-pay the LLM cost
    for chunks that didn't change.

    `full_documents_by_source` maps a source path -> full concatenated
    document text, used to give the LLM the whole-document view it needs
    to write a meaningful situating blurb (the reference's `doc.text`).
    """
    llm = llm or LLM()
    cache_path = cache_path or settings.contextual_chunks_path
    cache: Dict[str, str] = load_json(cache_path, default={})

    contextualized: List[Document] = []
    new_cache_entries = 0

    for chunk in tqdm(chunks, desc="contextualizing"):
        key = _chunk_hash(chunk)

        if key in cache:
            context = cache[key]
        else:
            source = chunk.metadata.get("source", "unknown")
            whole_document = full_documents_by_source.get(source, chunk.page_content)
            context = contextualize_one(llm, whole_document, chunk.page_content)
            cache[key] = context
            new_cache_entries += 1

        # Mirrors: text = f"{ctx}\n\n{ch}" if ctx else ch
        prepended = f"{context}\n\n{chunk.page_content}" if context else chunk.page_content

        new_doc = Document(
            page_content=prepended,
            metadata={**chunk.metadata, "contextual_prefix": context},
        )
        contextualized.append(new_doc)

    if new_cache_entries:
        save_json(cache_path, cache)
        logger.info(
            "Cached %d contextualized chunks -> %s (%d new, %d total)",
            len(contextualized),
            cache_path,
            new_cache_entries,
            len(cache),
        )
    else:
        logger.info("Loading cached contextualized chunks from %s", cache_path)

    return contextualized


def contextual_search(
    query: str,
    rerank_k: Optional[int] = None,
) -> List[Document]:
    """
    Query-time entrypoint for M3.

    Identical retrieval mechanics to hybrid_search (dense + BM25 + RRF +
    cross-encoder) — exactly as in the reference, where M3's `build_ctx_engine`
    is the same HybridRerankRetriever wired over `ctx_nodes`. Which
    vectorstore/BM25 index is "live" is controlled by which one ingest.py
    most recently built and saved (i.e. whether `--contextual` was passed).
    """
    return hybrid.hybrid_search(query, rerank_k=rerank_k)

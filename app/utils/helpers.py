"""
app/utils/helpers.py

Generic utilities shared across retrieval strategies. The RRF fusion logic
here is a direct LangChain-Document port of the reference project's
`rrf_fuse()` from m2_hybrid.py:

    score(d) = Σ over retrievers r:  1 / (k + rank_r(d))      k = 60

(Note: the reference uses `1 / (k + rank)` with 0-indexed rank; we keep
that exact formula rather than the `rank+1` variant, so behavior matches.)

Also includes:
- doc_key(): stable identity for a Document, playing the role LlamaIndex's
  auto-generated `node_id` plays in the reference project's dedupe-by-id
  logic (`seen[n.node_id] = n`).
- dedupe_documents(): the LangChain equivalent of that dict-keyed-by-id
  dedupe pattern used in M4's decompose_query.
- JSON cache read/write helpers, used by M3's contextual chunk cache.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def doc_key(doc: Document) -> str:
    """
    Stable identity for a Document across retrievers — the LangChain
    equivalent of LlamaIndex's `node.node_id`.

    Prefers metadata['chunk_id'] (set during ingest). Falls back to a
    hash of (source, content) for documents that didn't pass through our
    chunker (e.g. ad-hoc Documents in tests).
    """
    chunk_id = doc.metadata.get("chunk_id")
    source = doc.metadata.get("source", "")
    if chunk_id is not None:
        return f"{source}::{chunk_id}"
    return f"{source}::{hash(doc.page_content)}"


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Document]],
    k: int = 60,
    top_n: int = 20,
) -> List[Document]:
    """
    RRF, ported from the reference project's rrf_fuse():

        score(d) = Σ 1 / (k + rank_r(d))   for each retriever r that returned d
        we can change the denominator reading but this suits it we can optimise this as well as per the data set available
    `ranked_lists` is e.g. [dense_results, bm25_results], each already
    sorted best-first (rank 0 = best, matching the reference's enumerate()).
    Documents that appear in only one list still get scored (lists they're
    absent from simply contribute 0), so a strong single-method hit can
    still surface — exactly as in the reference's dense-vs-BM25 demo.

    Returns up to `top_n` fused, deduplicated documents, best first.
    """
    scores: Dict[str, float] = {}
    doc_lookup: Dict[str, Document] = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list):
            key = doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            # Keep the first-seen instance of the doc for its content/metadata.
            doc_lookup.setdefault(key, doc)

    fused_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)

    fused_docs: List[Document] = []
    for key in fused_keys[:top_n]:
        doc = doc_lookup[key]
        # Surface the fused score in metadata for debugging/inspection.
        doc.metadata = {**doc.metadata, "rrf_score": scores[key]}
        fused_docs.append(doc)

    return fused_docs


def dedupe_documents(documents: Iterable[Document]) -> List[Document]:
    """
    Remove duplicate documents (by doc_key) while preserving order.
    LangChain equivalent of the reference's `seen[n.node_id] = n` pattern
    used in M4's decompose_query to merge sub-question retrievals.
    """
    seen: set = set()
    deduped: List[Document] = []
    for doc in documents:
        key = doc_key(doc)
        if key not in seen:
            seen.add(key)
            deduped.append(doc)
    return deduped


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " …[truncated]"


def parse_json_response(raw: str) -> Optional[Dict[str, Any]]:
    """
    Robustly extract and parse a JSON *object* from an LLM response.

    Handles the common failure modes of local LLMs:
      - Response wrapped in markdown code fences (```json ... ``` or ``` ... ```)
      - Stray prose before or after the JSON object
      - Newlines and whitespace inside the JSON value

    Returns the parsed dict, or None if no valid JSON object can be found.
    This intentionally accepts ONLY dicts (not arrays or primitives) since every
    agent (Planner, Writer, Critic) expects a JSON *object* as its output.

    Usage (in agents):
        parsed = parse_json_response(raw_llm_output)
        if parsed is None:
            # fall back to safe defaults
    """
    if not raw:
        return None

    text = raw.strip()

    # Step 1: strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()

    # Step 2: attempt a direct parse (common path: LLM returned clean JSON)
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # Step 3: extract the first balanced { ... } block from prose-wrapped output
    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        try:
            result = json.loads(brace_match.group(0))
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    return None

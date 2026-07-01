"""
app/rag/strategies/decomposition.py

M4 — Query Rewriting: HyDE + LLM Decomposition

LangChain/LM-Studio port of the reference project's m4_decomposition.py.
Two techniques, both ported:

1. HyDE (Hypothetical Document Embeddings) — `hyde_retrieve()`.
   Ask the LLM for a fake answer, then retrieve using THAT instead of the
   raw question, since the fake answer is written in the documentation's
   register rather than the question's register.

2. Decomposition — `decompose()` + `decomposition_search()`.
   Split a multi-hop question into sub-questions, retrieve each, dedupe,
   then rerank the merged pool against the ORIGINAL question (not the
   sub-questions) before synthesizing the final answer — exactly the
   reference's `make_decompose_query()` pipeline:

       sub_qs = decompose(q)
       fused = dedupe(retrieve(sq) for sq in sub_qs)
       reranked = rerank(q, fused)[:5]
       answer = generate(q, reranked)

WHY RERANK AGAINST THE ORIGINAL QUESTION:
    The sub-questions are scaffolding. The user asked the original
    question, not the sub-questions — reranking by the original keeps only
    chunks that bear on what was actually asked.

decompose(question)            -> List[str] sub-questions, via LM Studio
hyde_search(question)          -> List[Document], retrieved via the fake answer
decomposition_search(question) -> List[Document], retrieved + reranked
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

from langchain_core.documents import Document

from app.config import settings
from app.models.llm import LLM
from app.rag import reranker
from app.rag.strategies import hybrid
from app.utils.helpers import dedupe_documents
from app.utils.prompts import build_decomposition_prompt

logger = logging.getLogger(__name__)

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)

# Mirrors the reference's max_tokens=400 for the decomposition call.
DECOMPOSITION_MAX_TOKENS = 400


def _strip_code_fence(raw: str) -> str:
    """Mirrors the reference's defensive fence-stripping:

        if r.startswith("```"):
            r = r.split("```")[1]
            if r.startswith("json"):
                r = r[4:]
    """
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 2:
            raw = parts[1]
            if raw.startswith("json"):
                raw = raw[4:]
    return raw.strip()


def _parse_subquestions(raw: str, fallback_question: str) -> List[str]:
    """
    Parse the LLM's JSON-array response. Local models served via LM Studio
    don't always emit clean JSON despite instructions, so this is more
    defensive than the reference's `json.loads(r.strip())` — it strips
    fences first (like the reference) and additionally falls back to
    extracting the first [...] block if there's stray prose around it.

    On any parse failure: returns [fallback_question], i.e. "no
    decomposition" — same graceful degradation as the reference's
    `except Exception: return [q]`.
    """
    cleaned = _strip_code_fence(raw)

    try:
        parsed = json.loads(cleaned)
        sub_questions = [str(q).strip() for q in parsed if str(q).strip()]
        if sub_questions:
            return sub_questions
    except Exception:
        pass

    # Fallback: try to pull the first [...] block out of stray prose.
    match = _JSON_ARRAY_RE.search(cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            sub_questions = [str(q).strip() for q in parsed if str(q).strip()]
            if sub_questions:
                return sub_questions
        except Exception:
            pass

    logger.warning("Decomposition output did not parse as JSON, falling back. Raw: %r", raw)
    return [fallback_question]


def decompose(question: str, llm: Optional[LLM] = None) -> List[str]:
    """
    Ask the LLM to split `question` into sub-questions.

    Direct port of the reference's `decompose()`:
        r = sync_client.chat.completions.create(
            model=PLANNER_MODEL,
            messages=[{"role": "user", "content": DECOMPOSE_PROMPT.format(q=q)}],
            max_tokens=400, temperature=0,
        )

    Note: the reference uses a stronger PLANNER_MODEL (Sonnet) than the
    GENERATION_MODEL (Haiku) used elsewhere, because structured JSON output
    reliability matters here. Since this project has only ONE local model
    provider (LM Studio), there's no equivalent split — `settings.llm_model`
    is used for every call. If you load multiple models in LM Studio, you
    can pass a differently-configured `LLM(model=...)` instance here.
    """
    llm = llm or LLM()
    prompt = build_decomposition_prompt(question)

    raw = llm.complete(
        prompt,
        system_prompt="You are a precise query planner that outputs only JSON.",
        temperature=0.0,
        max_tokens=DECOMPOSITION_MAX_TOKENS,
    )

    sub_questions = _parse_subquestions(raw, fallback_question=question)
    logger.info("Decomposed question into %d sub-question(s): %s", len(sub_questions), sub_questions)
    return sub_questions


def hyde_search(
    question: str,
    llm: Optional[LLM] = None,
    rerank_k: Optional[int] = None,
) -> List[Document]:
    """
    HyDE retrieval. Delegates to app.rag.strategies.hyde.hyde_search.

    This shim is kept for backward compatibility — retrieve.py previously
    called decomposition.hyde_search(). New code should import directly from
    app.rag.strategies.hyde.
    """
    from app.rag.strategies.hyde import hyde_search as _hyde_search

    return _hyde_search(question=question, llm=llm, rerank_k=rerank_k)


def decomposition_search(
    question: str,
    llm: Optional[LLM] = None,
    rerank_k: Optional[int] = None,
    per_subquestion_k: int = 10,
    use_reranker: bool = True,
) -> List[Document]:
    """
    Full M4 decomposition pipeline, ported from `make_decompose_query()`:

        sub_qs = decompose(q)
        fused = dedupe(retrieve(sq) for sq in sub_qs)   # by node_id / doc_key
        reranked = rerank(q, fused)[:5]                  # against ORIGINAL q
        # (answer synthesis happens one layer up, in research_pipeline.py)

    For each sub-question, hybrid retrieval runs WITHOUT its own reranking
    step (use_reranker=False) so we don't pay for N cross-encoder passes —
    we merge all candidates first and rerank once against the original
    question, exactly matching the reference's "rerank against the
    ORIGINAL question, not whichever sub-question retrieved" comment.

    Args:
        use_reranker: If False, skip the final rerank and return the merged,
                      deduplicated list truncated to rerank_k. Set False when
                      retrieve_from_plan() will rerank once at the end across
                      all combined strategy outputs.
    """
    sub_questions = decompose(question, llm=llm)

    all_candidates: List[Document] = []
    for sub_q in sub_questions:
        candidates = hybrid.hybrid_search(
            sub_q,
            rerank_k=per_subquestion_k,
            use_reranker=False,
        )
        for doc in candidates:
            doc.metadata = {**doc.metadata, "source_subquestion": sub_q}
        all_candidates.extend(candidates)

    merged = dedupe_documents(all_candidates)
    logger.debug(
        "decomposition_search: %d sub-questions -> %d merged candidates before rerank",
        len(sub_questions),
        len(merged),
    )

    if not merged:
        return []

    if not use_reranker:
        return merged[: (rerank_k or settings.rerank_top_k)]

    return reranker.rerank(question, merged, top_k=rerank_k or settings.rerank_top_k)

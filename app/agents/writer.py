"""
app/agents/writer.py

Grounded answer synthesis agent with inline source citation.

The Writer is called by ResearchPipeline after retrieval. It receives the
user's question and the retrieved documents and produces a structured answer
with [Source N] inline citations and a self-assessed confidence score.

If the Critic rejects the initial draft, ResearchPipeline calls redraft()
with the Critic's feedback to produce an improved answer. The Writer never
calls the Critic itself — that dependency flows through the pipeline only.

Key design decisions:
  - Uses get_llm(ModelRole.WRITER) — model name/temperature never appears here.
  - WriterOutput is a typed dataclass consumed by Critic and PipelineResult.
  - Context is formatted with numbered [Source N] headers so the LLM can
    produce citations that survive the Critic's grounding check.
  - Bounded context (MAX_CONTEXT_CHARS) prevents prompt overflow on local LLMs.
  - Defensive JSON parsing + graceful fallback (raw text as answer) so the
    pipeline never hard-fails due to formatting issues.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.documents import Document

from app.models.llm import LLM, ModelRole, get_llm
from app.utils.helpers import parse_json_response
from app.utils.prompts import build_writer_prompt, build_writer_redraft_prompt

logger = logging.getLogger(__name__)

# Cap total context characters fed to the Writer. Local LLMs have limited
# context windows; exceeding them causes silent truncation or errors.
_MAX_CONTEXT_CHARS = 12_000


@dataclass
class WriterOutput:
    """
    Structured answer from the Writer agent.

    Fields:
        answer:     Full answer with [Source N] inline citations.
        sources:    List of source descriptions ("Source N: path — what was used").
        confidence: Writer's self-assessed confidence that the context fully
                    answers the question. 0.0 = irrelevant context, 1.0 = perfect.
    """
    answer: str
    sources: List[str] = field(default_factory=list)
    confidence: float = 0.5


def _format_context(documents: List[Document]) -> str:
    """
    Format retrieved documents for the Writer's prompt with numbered [Source N]
    headers so the LLM can produce verifiable inline citations.
    """
    parts: List[str] = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_str = f" (page {page})" if page is not None else ""
        header = f"[Source {i}] {source}{page_str}"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def _parse_writer_output(raw: str) -> WriterOutput:
    """
    Parse format from a Writer LLM response (markdown + <metadata> + JSON).

    Fallback strategy on any parse failure: treat the entire raw response as
    the answer text (better than crashing), assign empty sources, low confidence.
    """
    import re
    answer_part = raw
    metadata_part = ""

    # Look for <metadata>...</metadata> block (case insensitive, dot matches newline)
    match = re.search(r'<metadata>(.*?)</metadata>', raw, re.DOTALL | re.IGNORECASE)
    if match:
        metadata_part = match.group(1).strip()
        answer_part = raw[:match.start()].strip()
    elif "<metadata>" in raw.lower():
        # Fallback if closing tag is missing
        parts = re.split(r'<metadata>', raw, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) > 1:
            answer_part = parts[0].strip()
            metadata_part = parts[1].strip()

    # Try parsing metadata if it exists, or try parsing the whole raw string 
    # if it happens to be valid JSON (fallback)
    parsed = parse_json_response(metadata_part) or parse_json_response(raw)

    if parsed:
        # If the LLM returned pure JSON with an 'answer' key, use that
        if "answer" in parsed and not metadata_part:
            answer = str(parsed.get("answer", "")).strip()
        else:
            answer = answer_part

        sources = [str(s).strip() for s in parsed.get("sources", []) if str(s).strip()]
        try:
            confidence = float(parsed.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError):
            confidence = 0.5

        if answer:
            return WriterOutput(answer=answer, sources=sources, confidence=confidence)

    # All parsing failed — use the text as the answer.
    if not answer_part:
        answer_part = "Unable to generate an answer from the retrieved context."
        
    return WriterOutput(
        answer=answer_part.strip(),
        sources=[],
        confidence=0.3,
    )


class Writer:
    """
    Synthesizes grounded, citation-aware research answers from retrieved documents.

    Responsibilities:
      - draft():   Produce an initial answer from retrieved docs.
      - redraft():  Revise a rejected answer using Critic feedback.

    The Writer never hallucinate facts not present in the context — its prompt
    explicitly forbids outside knowledge. The Critic independently verifies this.

    Usage:
        writer = Writer()
        output = writer.draft(question, documents)
        if not approved:
            revised = writer.redraft(question, documents, critic_feedback)
    """

    def __init__(self) -> None:
        pass

    def draft(self, question: str, documents: List[Document], llm: Optional[LLM] = None) -> WriterOutput:
        """
        Generate an initial grounded answer from retrieved documents.

        Args:
            question:  The user's original question.
            documents: Retrieved (and optionally reranked) documents.

        Returns:
            WriterOutput with answer, source citations, and confidence score.
        """
        if not documents:
            logger.warning("Writer.draft(): called with empty documents list.")
            return WriterOutput(
                answer="No relevant context was retrieved to answer this question.",
                sources=[],
                confidence=0.0,
            )

        context = _format_context(documents)
        if len(context) > _MAX_CONTEXT_CHARS:
            logger.debug(
                "Writer: context truncated from %d to %d chars.", len(context), _MAX_CONTEXT_CHARS
            )
            context = context[:_MAX_CONTEXT_CHARS] + "\n\n…[context truncated for length]"

        prompt = build_writer_prompt(question=question, context=context)

        llm = llm or get_llm(ModelRole.WRITER)
        try:
            raw = llm.complete(prompt)
        except Exception as exc:
            logger.error("Writer.draft() LLM call failed (%s).", exc)
            return WriterOutput(
                answer="An error occurred while generating the answer. Please try again.",
                sources=[],
                confidence=0.0,
            )

        logger.debug("Writer draft raw (first 300 chars): %r", raw[:300])
        return _parse_writer_output(raw)

    def redraft(
        self,
        question: str,
        documents: List[Document],
        feedback: str,
        llm: Optional[LLM] = None,
    ) -> WriterOutput:
        """
        Revise a previously rejected answer based on Critic feedback.

        The same retrieved documents are reused (retrieval is not re-run),
        but the Critic's specific issues and rewrite instructions are included
        in the prompt to guide the revision.

        Args:
            question:  The user's original question.
            documents: The same documents used in the original draft.
            feedback:  Specific rewrite instructions from the Critic.

        Returns:
            Revised WriterOutput (typically with higher Critic score).
        """
        if not documents:
            logger.warning("Writer.redraft(): called with empty documents list.")
            return WriterOutput(
                answer="No relevant context was retrieved to answer this question.",
                sources=[],
                confidence=0.0,
            )

        context = _format_context(documents)
        if len(context) > _MAX_CONTEXT_CHARS:
            context = context[:_MAX_CONTEXT_CHARS] + "\n\n…[context truncated for length]"

        prompt = build_writer_redraft_prompt(
            question=question,
            context=context,
            feedback=feedback,
        )

        llm = llm or get_llm(ModelRole.WRITER)
        try:
            raw = llm.complete(prompt)
        except Exception as exc:
            logger.error("Writer.redraft() LLM call failed (%s).", exc)
            return WriterOutput(
                answer="An error occurred during answer revision. Please try again.",
                sources=[],
                confidence=0.0,
            )

        logger.debug("Writer redraft raw (first 300 chars): %r", raw[:300])
        return _parse_writer_output(raw)

    def stream_draft(
        self, 
        question: str, 
        documents: List[Document], 
        on_token: Optional[Callable[[str], None]] = None,
        llm: Optional[LLM] = None
    ) -> WriterOutput:
        """
        Generate a grounded answer and stream tokens.
        """
        if not documents:
            logger.warning("Writer.stream_draft(): called with empty documents list.")
            return WriterOutput(
                answer="No relevant context was retrieved to answer this question.",
                sources=[],
                confidence=0.0,
            )

        context = _format_context(documents)
        if len(context) > _MAX_CONTEXT_CHARS:
            context = context[:_MAX_CONTEXT_CHARS] + "\n\n…[context truncated for length]"

        prompt = build_writer_prompt(question=question, context=context)

        raw = ""
        is_metadata = False
        delimiter = "<metadata>"
        buffer = ""
        
        llm = llm or get_llm(ModelRole.WRITER)
        try:
            for chunk in llm.stream(prompt):
                raw += chunk
                if is_metadata:
                    continue
                    
                buffer += chunk
                
                # Check if the buffer contains the start tag
                if delimiter in buffer.lower():
                    is_metadata = True
                    continue
                
                # Hold enough characters to prevent yielding a partial tag
                if len(buffer) > len(delimiter):
                    safe_part = buffer[:-len(delimiter)]
                    buffer = buffer[-len(delimiter):]
                    if on_token:
                        on_token(safe_part)
                        import time
                        time.sleep(0.01)  # Ensure React has time to render, even on cache hits
                        
            if not is_metadata and on_token and buffer:
                on_token(buffer)
                
        except Exception as exc:
            logger.error("Writer.stream_draft() LLM call failed (%s).", exc)
            return WriterOutput(
                answer="An error occurred while generating the answer. Please try again.",
                sources=[],
                confidence=0.0,
            )

        return _parse_writer_output(raw)

    def stream_redraft(
        self,
        question: str,
        documents: List[Document],
        feedback: str,
        on_token: Optional[Callable[[str], None]] = None
    ) -> WriterOutput:
        """
        Revise a rejected answer and stream tokens.
        """
        if not documents:
            return WriterOutput(
                answer="No relevant context was retrieved to answer this question.",
                sources=[],
                confidence=0.0,
            )

        context = _format_context(documents)
        if len(context) > _MAX_CONTEXT_CHARS:
            context = context[:_MAX_CONTEXT_CHARS] + "\n\n…[context truncated for length]"

        prompt = build_writer_redraft_prompt(question=question, context=context, feedback=feedback)

        raw = ""
        is_metadata = False
        delimiter = "<metadata>"
        buffer = ""
        
        try:
            for chunk in self.llm.stream(prompt):
                raw += chunk
                if is_metadata:
                    continue
                    
                buffer += chunk
                
                if delimiter in buffer.lower():
                    is_metadata = True
                    continue
                
                if len(buffer) > len(delimiter):
                    safe_part = buffer[:-len(delimiter)]
                    buffer = buffer[-len(delimiter):]
                    if on_token:
                        on_token(safe_part)
                        import time
                        time.sleep(0.01)
                        
            if not is_metadata and on_token and buffer:
                on_token(buffer)
                
        except Exception as exc:
            logger.error("Writer.stream_redraft() LLM call failed (%s).", exc)
            return WriterOutput(
                answer="An error occurred during answer revision. Please try again.",
                sources=[],
                confidence=0.0,
            )

        return _parse_writer_output(raw)

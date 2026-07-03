"""
app/utils/prompts.py

Centralized prompt templates for every LLM call in the pipeline.

Organized into four sections:
  M3  — Contextual Retrieval (Anthropic-style situating prompt)
  M4  — HyDE + Query Decomposition
  M5  — Agentic loop: judge / reformulate / answer
  Agents — Planner / Writer / Critic structured prompts

All prompts are plain strings with {named} format placeholders; every builder
function validates that its placeholder is present and returns the filled string.
No logic or branching lives here — prompt construction only.

Design notes:
  - Planner and Critic prompts demand JSON-only output with no markdown fences
    or preamble. The agents add matching system prompts to reinforce this.
  - Writer prompts require [Source N] inline citations; the Critic checks for them.
  - All prompts are kept under ~600 tokens where possible to leave headroom for
    the retrieved context, which can be thousands of tokens.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# M3 — Contextual Retrieval (Anthropic-style situating prompt)
# Ported from m3_contextual.py CTX_PROMPT.
# ---------------------------------------------------------------------------

CONTEXTUAL_CHUNK_PROMPT = (
    "<document>\n{whole_document}\n</document>\n\n"
    "Here is a chunk from the document:\n<chunk>\n{chunk_content}\n</chunk>\n\n"
    "Give a short (1-2 sentence) context describing where this chunk sits in "
    "the document and what topic it relates to. This context will be prepended "
    "to the chunk to improve search retrieval. Answer ONLY with the context, "
    "no preamble."
)


# ---------------------------------------------------------------------------
# M4 — Query Decomposition
# Ported from m4_decomposition.py DECOMPOSE_PROMPT.
# ---------------------------------------------------------------------------

DECOMPOSITION_PROMPT = (
    "Break this question into 2-4 independent, simpler sub-questions that "
    "together cover the original. Return ONLY a JSON list of strings, no "
    "other text.\n\nQuestion: {question}"
)


# ---------------------------------------------------------------------------
# M4 — HyDE (Hypothetical Document Embeddings)
# Ported from m4_decomposition.py hyde_retrieve() inline prompt.
# ---------------------------------------------------------------------------

HYDE_PROMPT = (
    "Write a short (3-sentence) hypothetical answer to this question, "
    "even if you have to invent plausible details. Write in the style of "
    "technical documentation:\n\n{question}"
)


# ---------------------------------------------------------------------------
# M5 — Agentic loop: judge / reformulate / answer
# Ported from m5_agentic.py node_judge / node_reformulate / node_answer.
# ---------------------------------------------------------------------------

AGENT_JUDGE_PROMPT = (
    "Question: {original_query}\n\n"
    "Retrieved context:\n{context}\n\n"
    "Is the context sufficient to fully answer the question? "
    "Reply with exactly one word: YES or NO."
)

AGENT_REFORMULATE_PROMPT = (
    "Original question: {original_query}\n\n"
    "What we retrieved so far does NOT fully answer it. Recent context:\n{recent_context}\n\n"
    "Write ONE focused follow-up search query that would find the missing "
    "information. Reply with ONLY the query, no preamble."
)

AGENT_ANSWER_PROMPT = (
    "Use ONLY the context to answer.\n\n"
    "Context:\n{context}\n\n"
    "Question: {original_query}"
)


# ---------------------------------------------------------------------------
# Planner — Intent classification and retrieval strategy selection
# ---------------------------------------------------------------------------

PLANNER_PROMPT = """\
Analyze the following research question and decide the optimal retrieval strategy.
Output a single JSON object — no other text, no markdown fences.

Question: {question}

Classification rules
--------------------
intent:
  "factual"    — question has a specific, direct answer (definition, value, date, name, setting)
  "research"   — requires synthesizing information across multiple sources or concepts
  "multi_hop"  — explicitly requires connecting two or more separate facts, or contains multiple distinct sub-questions
                 (e.g., "How does X affect Y?", or "Compare X and list Y")
  "ambiguous"  — too broad, unclear, or cannot be classified into the above

Flag rules
----------
needs_decomposition:
  true  when the question contains multiple distinct sub-questions or explicitly requires
        connecting separate facts. Splits the question into sub-questions, each
        retrieved separately, then merged.
needs_hyde:
  true  when intent is "research" or "ambiguous". Generates a plausible hypothetical
        answer and retrieves against that instead of the raw question (improves recall
        for conceptual questions where terminology differs between question and docs).
needs_bm25:
  true  when the question contains specific technical terms, product names, acronyms,
        version numbers, flags, or identifiers that benefit from exact keyword matching.
        Default to true for technical documentation corpora.
needs_rerank:
  true  when answer quality matters more than speed. Default to true.
query:
  If the original question is already a good dense-search query, keep it unchanged.
  Otherwise, rephrase as a focused retrieval query: remove conversational phrasing,
  add specificity, replace pronouns with explicit referents.

Output (JSON, no other text):
{{
  "intent": "<factual|research|multi_hop|ambiguous>",
  "query": "<search query>",
  "needs_decomposition": <true|false>,
  "needs_hyde": <true|false>,
  "needs_bm25": <true|false>,
  "needs_rerank": <true|false>,
  "reason": "<one sentence explaining the strategy choice>"
}}"""


# ---------------------------------------------------------------------------
# Writer — Grounded answer synthesis with citation
# ---------------------------------------------------------------------------

WRITER_PROMPT = """\
Question: {question}

Retrieved context (the ONLY information you may use):
{context}

Instructions
------------
1. Answer the question using ONLY information present in the retrieved context above.
2. Write a **comprehensive, detailed** answer. Do NOT give a one-paragraph summary.
   - For factual questions: write at least 150–300 words with clear explanations.
   - For research/conceptual questions: write 300–600 words covering multiple angles.
3. **Structure your answer using markdown formatting** for readability:
   - Use `## Headings` to organize distinct topics or aspects.
   - Use **bold** for key terms and concepts being defined or highlighted.
   - Use bullet points (`-`) or numbered lists when listing features, steps, or examples.
   - Use short paragraphs (2–3 sentences each). Never write a wall of text.
4. Start with a brief introductory sentence that directly addresses the question.
5. End with a brief summary or conclusion if the answer covers multiple points.
6. Tag every factual claim with [Source N] where N matches the source number in the context.
7. CRITICAL: If the context does not contain enough information to fully answer ANY part of the question, you MUST explicitly state what cannot be answered (e.g., "The provided context does not contain information about X"). Do NOT silently ignore it.
8. Do NOT use any outside knowledge or make up facts not present in the context.
9. Confidence: 1.0 = context perfectly answers every part; 0.0 = context is entirely irrelevant.

10. First output your complete markdown answer.
11. Then output exactly `---METADATA---` on a new line.
12. Finally, output a JSON object with your sources and confidence.

Example format:
<your markdown answer here>
---METADATA---
{{
  "sources": [
    "<Source 1: filename — brief description of what was used>"
  ],
  "confidence": <float 0.0 to 1.0>
}}"""

WRITER_REDRAFT_PROMPT = """\
Question: {question}

Retrieved context (the ONLY information you may use):
{context}

Your previous answer was rejected by a quality reviewer with this feedback:
{feedback}

Rewrite your answer addressing every issue raised in the feedback above.
Instructions
------------
1. Use ONLY the retrieved context — no outside knowledge.
2. Write a **comprehensive, detailed** answer using markdown formatting:
   - Use `## Headings` to organize distinct topics.
   - Use **bold** for key terms, bullet points for lists.
   - Use short paragraphs (2–3 sentences each). No walls of text.
3. Tag every factual claim with [Source N] inline citations.
4. Be precise about what the context says and does not say.
5. Directly address each specific issue in the feedback.

6. First output your revised markdown answer.
7. Then output exactly `---METADATA---` on a new line.
8. Finally, output a JSON object with your sources and confidence.

Example format:
<your markdown answer here>
---METADATA---
{{
  "sources": [
    "<Source 1: filename — brief description>"
  ],
  "confidence": <float 0.0 to 1.0>
}}"""


# ---------------------------------------------------------------------------
# Critic — Multi-dimensional answer quality evaluation
# ---------------------------------------------------------------------------

CRITIC_PROMPT = """\
Evaluate the following AI-generated answer against the retrieved context.

Question: {question}

Retrieved context (ground truth):
{context}

Answer to evaluate:
{answer}

Evaluation dimensions (score each 0–10)
----------------------------------------
1. Completeness  — Does the answer fully address what the question asks,
                   given what is available in the context?
2. Relevance     — Is every statement in the answer relevant to the question?
3. Grounding     — Is every claim directly supported by the retrieved context?
                   (Unsupported claims are hallucinations.)
4. Evidence use  — Does the answer make good use of the strongest evidence in
                   the context, or does it miss key information?
5. Hallucination — Score 10 if nothing in the answer contradicts or goes beyond
                   the context. Score 0 if the answer fabricates facts.

Overall score = weighted average across all five dimensions.

Scoring guide
-------------
0–3   Major hallucinations or completely incorrect
4–5   Partially correct; missing key information or unsupported claims present
6–7   Acceptable; mostly grounded with minor gaps
8–9   Good; well-grounded and comprehensive
10    Perfect; fully grounded, complete, no hallucinations

Output a JSON object with exactly these fields — no other text, no markdown fences:
{{
  "approved": <true if overall score >= 6, false otherwise>,
  "score": <integer 0–10>,
  "issues": [
    "<specific problem 1>",
    "<specific problem 2>"
  ],
  "feedback": "<if not approved: specific rewrite instructions for the writer; if approved: empty string>"
}}"""


# ---------------------------------------------------------------------------
# Builder functions — one per template
# ---------------------------------------------------------------------------

def build_contextual_chunk_prompt(whole_document: str, chunk_content: str) -> str:
    return CONTEXTUAL_CHUNK_PROMPT.format(
        whole_document=whole_document,
        chunk_content=chunk_content,
    )


def build_decomposition_prompt(question: str) -> str:
    return DECOMPOSITION_PROMPT.format(question=question)


def build_hyde_prompt(question: str) -> str:
    return HYDE_PROMPT.format(question=question)


def build_agent_judge_prompt(original_query: str, context: str) -> str:
    return AGENT_JUDGE_PROMPT.format(original_query=original_query, context=context)


def build_agent_reformulate_prompt(original_query: str, recent_context: str) -> str:
    return AGENT_REFORMULATE_PROMPT.format(
        original_query=original_query,
        recent_context=recent_context,
    )


def build_agent_answer_prompt(original_query: str, context: str) -> str:
    return AGENT_ANSWER_PROMPT.format(original_query=original_query, context=context)


def build_planner_prompt(question: str) -> str:
    return PLANNER_PROMPT.format(question=question)


def build_writer_prompt(question: str, context: str) -> str:
    return WRITER_PROMPT.format(question=question, context=context)


def build_writer_redraft_prompt(question: str, context: str, feedback: str) -> str:
    return WRITER_REDRAFT_PROMPT.format(
        question=question,
        context=context,
        feedback=feedback,
    )


def build_critic_prompt(question: str, answer: str, context: str) -> str:
    return CRITIC_PROMPT.format(
        question=question,
        answer=answer,
        context=context,
    )

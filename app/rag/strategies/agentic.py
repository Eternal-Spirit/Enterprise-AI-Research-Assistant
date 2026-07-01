"""
app/rag/strategies/agentic.py

M5 — Agentic RAG (LangGraph state machine)

LangChain/LM-Studio port of the reference project's m5_agentic.py.

THE PROBLEM THIS SOLVES (same as reference):
    Some queries are genuinely ambiguous and have no clean decomposition.
    The model has to TRY a retrieval, look at what it got back, decide
    whether it's sufficient, and if not, reformulate the query and try
    again. That's an agent loop, not a fixed pipeline.

THE STATE MACHINE (identical structure to the reference):

    START -> retrieve -> judge --sufficient?--> answer -> END
                ^                  |
                |                 NO
                +---- reformulate -+

THE 3-ITERATION CAP IS NON-NEGOTIABLE:
    Without a cap, the agent can loop forever on an impossible query. The
    cap (settings.max_agent_iterations, default 3) is what makes this safe
    to run at all — exactly the reference's reasoning.

WHEN TO USE THIS IN PRODUCTION (same routing principle as the reference):
    NOT on every query — the agent costs 3-10x the tokens of M2's
    hybrid+rerank for marginal gains on most queries. Route:

        Simple factual / lookup       -> M2 hybrid_search       (most traffic)
        Multi-hop / known structure   -> M4 decomposition_search
        Genuinely ambiguous           -> M5 agentic_search       (this module)

    See app/rag/retrieve.py's Strategy enum / M5 routing comment for where
    that router lives.

agentic_search(question) -> List[Document] (the chunks accumulated across
the agent's iterations, reranked-free — same as the reference, which feeds
ALL accumulated chunks, not just the last batch, into the final answer).
"""

from __future__ import annotations

import logging
from typing import List, Optional, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

from app.config import settings
from app.models.llm import LLM
from app.rag.strategies import hybrid
from app.utils.prompts import (
    build_agent_answer_prompt,
    build_agent_judge_prompt,
    build_agent_reformulate_prompt,
)

logger = logging.getLogger(__name__)

# Mirrors the reference's bounded prompt sizes:
#   judge:       last 10 chunks, max_tokens=8  (one word + safety margin)
#   reformulate: last 3 chunks (~1500 chars), max_tokens=80
#   answer:      all chunks, max_tokens=600
JUDGE_CONTEXT_WINDOW = 10
JUDGE_MAX_TOKENS = 8
REFORMULATE_CONTEXT_WINDOW = 3
REFORMULATE_CONTEXT_CHAR_LIMIT = 1500
REFORMULATE_MAX_TOKENS = 80
ANSWER_MAX_TOKENS = 1200

# How many documents to pull per retrieve step within the agent loop.
AGENT_RETRIEVE_K = 5


class AgentState(TypedDict):
    """
    The state that flows through every node in the graph. LangGraph passes
    this dict to each node; nodes return a partial dict that gets merged
    into the running state — identical contract to the reference.
    """
    query: str                 # current search query (changes after reformulate)
    original_query: str        # the user's original question (for judge + answer)
    chunks: List[Document]     # accumulated retrieved chunks across all iterations
    sufficient: bool           # judge's verdict on whether to stop
    iterations: int            # how many retrieve->judge cycles we've done
    answer: str                # final synthesized answer (only set in node_answer)


def _format_context(chunks: List[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in chunks)


def build_agent(llm: Optional[LLM] = None):
    """
    Build the LangGraph state machine. Returns a compiled graph.

    Direct port of the reference's `build_agent()`. The four nodes:
      retrieve    — pull chunks for the current query, append to state
      judge       — ask the LLM if context is sufficient (one-word answer)
      reformulate — ask the LLM to write a better query
      answer      — synthesize final answer from all accumulated chunks

    Retrieval here uses M2's hybrid_search (dense+BM25+RRF+rerank) instead
    of the reference's plain HybridRerankRetriever — same role, same
    "retrieve chunks for this query" contract.
    """
    llm = llm or LLM()

    def node_retrieve(state: AgentState) -> dict:
        """Pull chunks for the current query and append to state."""
        new_chunks = hybrid.hybrid_search(state["query"], rerank_k=AGENT_RETRIEVE_K)
        logger.info(
            "[iter %d] retrieve(%r) -> %d chunks",
            state["iterations"] + 1,
            state["query"][:60],
            len(new_chunks),
        )
        return {
            "chunks": state["chunks"] + new_chunks,
            "iterations": state["iterations"] + 1,
        }

    def node_judge(state: AgentState) -> dict:
        """
        Ask the LLM whether the accumulated context can answer the question.

        Context is capped to the last JUDGE_CONTEXT_WINDOW chunks to bound
        prompt size as iterations accumulate — mirrors the reference's
        `s["chunks"][-10:]`.
        """
        context = _format_context(state["chunks"][-JUDGE_CONTEXT_WINDOW:])
        prompt = build_agent_judge_prompt(state["original_query"], context)

        raw = llm.complete(
            prompt,
            system_prompt="You answer with exactly one word: YES or NO.",
            temperature=0.0,
            max_tokens=JUDGE_MAX_TOKENS,
        )
        sufficient = raw.strip().upper().startswith("YES")
        logger.info(
            "[iter %d] judge -> %s",
            state["iterations"],
            "sufficient" if sufficient else "NOT sufficient",
        )
        return {"sufficient": sufficient}

    def node_reformulate(state: AgentState) -> dict:
        """
        Generate a fresh search query to fill the gap. Passing only the
        LAST few chunks (not all of them) keeps the LLM focused on what's
        missing rather than re-summarizing what we already have — mirrors
        the reference's `s["chunks"][-3:]` capped to 1500 chars.
        """
        recent_chunks = state["chunks"][-REFORMULATE_CONTEXT_WINDOW:]
        recent_context = "\n".join(doc.page_content for doc in recent_chunks)
        recent_context = recent_context[:REFORMULATE_CONTEXT_CHAR_LIMIT]

        prompt = build_agent_reformulate_prompt(state["original_query"], recent_context)
        new_query = llm.complete(
            prompt,
            system_prompt="You write a single focused search query, nothing else.",
            temperature=0.0,
            max_tokens=REFORMULATE_MAX_TOKENS,
        ).strip()

        logger.info("[iter %d] reformulate -> %r", state["iterations"], new_query[:80])
        return {"query": new_query}

    def node_answer(state: AgentState) -> dict:
        """Synthesize the final answer from ALL accumulated chunks."""
        context = _format_context(state["chunks"])
        prompt = build_agent_answer_prompt(state["original_query"], context)
        answer = llm.complete(
            prompt,
            system_prompt="Answer using only the provided context.",
            temperature=0.0,
            max_tokens=ANSWER_MAX_TOKENS,
        )
        return {"answer": answer}

    def should_continue(state: AgentState) -> str:
        """
        The conditional edge: keep iterating or terminate?

        Two terminal conditions, identical to the reference:
          1. judge said context is sufficient -> done, write the answer
          2. iteration cap reached -> write the answer with what we have
             (the cap is what makes this safe — without it an agent could
             loop forever on an impossible query)
        """
        if state["sufficient"] or state["iterations"] >= settings.max_agent_iterations:
            return "answer"
        return "reformulate"

    # ---- Wire up the graph (identical topology to the reference) ----
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("judge", node_judge)
    graph.add_node("reformulate", node_reformulate)
    graph.add_node("answer", node_answer)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "judge")
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("answer", END)
    graph.add_conditional_edges(
        "judge",
        should_continue,
        {"reformulate": "reformulate", "answer": "answer"},
    )
    return graph.compile()


def agentic_search(
    question: str,
    llm: Optional[LLM] = None,
) -> List[Document]:
    """
    Run the M5 agent loop and return the accumulated source documents.

    Mirrors the reference's:
        result = agent.invoke({
            "query": q, "original_query": q,
            "chunks": [], "sufficient": False, "iterations": 0, "answer": "",
        })

    The router/pipeline layer is expected to call `agentic_answer()` (below)
    instead if it wants the synthesized answer text directly, since the
    agent already produces one as part of its loop — unlike hybrid/
    contextual/decomposition, which only retrieve and leave generation to
    research_pipeline.py.
    """
    agent = build_agent(llm=llm)
    result = agent.invoke(
        {
            "query": question,
            "original_query": question,
            "chunks": [],
            "sufficient": False,
            "iterations": 0,
            "answer": "",
        }
    )
    return result["chunks"]


def agentic_answer(
    question: str,
    llm: Optional[LLM] = None,
) -> dict:
    """
    Run the M5 agent loop and return both the answer and the source chunks,
    since the agent (unlike the other strategies) already synthesizes an
    answer as its final node. Returns:
        {"answer": str, "contexts": List[Document], "iterations": int}
    """
    agent = build_agent(llm=llm)
    result = agent.invoke(
        {
            "query": question,
            "original_query": question,
            "chunks": [],
            "sufficient": False,
            "iterations": 0,
            "answer": "",
        }
    )
    return {
        "answer": result["answer"],
        "contexts": result["chunks"],
        "iterations": result["iterations"],
    }

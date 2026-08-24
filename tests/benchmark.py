"""
tests/benchmark.py

Automated evaluation pipeline for the Enterprise AI Research Assistant.

Runs a curated golden dataset through the ResearchPipeline and evaluates
each response on three dimensions using a custom LLM-as-a-Judge flow:

  1. Faithfulness (0.0–1.0): Are all claims supported by the retrieved context?
  2. Context Precision (0.0–1.0): What fraction of retrieved chunks are relevant?
  3. Answer Relevance (0.0–1.0): Does the answer address the question?

Also captures wall-clock latency and the pipeline's own Critic score.

Usage:
    python -m tests.benchmark
    python -m tests.benchmark --strategy hybrid
    python -m tests.benchmark --output my_report.md
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from app.config import settings
from app.models.llm import LLM
from app.pipeline.research_pipeline import ResearchPipeline, PipelineResult
from app.rag.retrieve import Strategy
from app.utils.helpers import parse_json_response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


# ---------------------------------------------------------------------------
# LLM-as-a-Judge prompt templates
# ---------------------------------------------------------------------------

FAITHFULNESS_PROMPT = """\
You are a strict grounding evaluator. Given a question, an answer, and the \
retrieved context, evaluate whether EVERY claim in the answer is supported \
by the context.

Question: {question}

Retrieved Context:
{context}

Answer to evaluate:
{answer}

Score the faithfulness from 0.0 to 1.0:
  0.0 = answer contains many unsupported claims (hallucinations)
  0.5 = some claims are supported, some are not
  1.0 = every claim is fully supported by the context

Output ONLY a JSON object:
{{"score": <float 0.0-1.0>, "reason": "<one sentence>"}}"""

CONTEXT_PRECISION_PROMPT = """\
You are a retrieval quality evaluator. Given a question and the retrieved \
chunks, evaluate what fraction of the chunks are actually relevant to \
answering the question.

Question: {question}

Retrieved Chunks:
{context}

Score the context precision from 0.0 to 1.0:
  0.0 = none of the chunks are relevant
  0.5 = about half are relevant
  1.0 = all chunks are highly relevant

Output ONLY a JSON object:
{{"score": <float 0.0-1.0>, "reason": "<one sentence>"}}"""

ANSWER_RELEVANCE_PROMPT = """\
You are an answer quality evaluator. Given a question and an answer, \
evaluate how well the answer addresses the question.

Question: {question}

Answer:
{answer}

Score the answer relevance from 0.0 to 1.0:
  0.0 = answer is completely off-topic
  0.5 = answer partially addresses the question
  1.0 = answer thoroughly and directly addresses the question

Output ONLY a JSON object:
{{"score": <float 0.0-1.0>, "reason": "<one sentence>"}}"""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    """Evaluation result for a single question."""
    question_id: int
    question: str
    strategy: str
    faithfulness: float = 0.0
    context_precision: float = 0.0
    answer_relevance: float = 0.0
    critic_score: Optional[int] = None
    writer_confidence: Optional[float] = None
    latency_seconds: float = 0.0
    num_sources: int = 0
    faithfulness_reason: str = ""
    context_precision_reason: str = ""
    answer_relevance_reason: str = ""


# ---------------------------------------------------------------------------
# Judge helper
# ---------------------------------------------------------------------------

def _judge_score(llm: LLM, prompt: str) -> float:
    """Run a judge prompt and extract the score. Returns 0.5 on failure."""
    try:
        raw = llm.complete(
            prompt,
            system_prompt="You are a precise evaluator. Output ONLY valid JSON.",
            temperature=0.0,
            max_tokens=100,
        )
        parsed = parse_json_response(raw)
        if parsed and "score" in parsed:
            score = float(parsed["score"])
            return max(0.0, min(1.0, score))
    except Exception as e:
        logger.warning("Judge call failed: %s", e)
    return 0.5


def _judge_score_with_reason(llm: LLM, prompt: str) -> tuple[float, str]:
    """Run a judge prompt and extract score + reason."""
    try:
        raw = llm.complete(
            prompt,
            system_prompt="You are a precise evaluator. Output ONLY valid JSON.",
            temperature=0.0,
            max_tokens=150,
        )
        parsed = parse_json_response(raw)
        if parsed and "score" in parsed:
            score = float(parsed["score"])
            reason = str(parsed.get("reason", "")).strip()
            return max(0.0, min(1.0, score)), reason
    except Exception as e:
        logger.warning("Judge call failed: %s", e)
    return 0.5, "Evaluation failed"


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def _format_context_for_judge(result: PipelineResult) -> str:
    """Format retrieved documents for the judge prompts."""
    parts: list[str] = []
    for i, doc in enumerate(result.source_documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_str = f" (page {page})" if page is not None else ""
        parts.append(f"[Chunk {i}] {source}{page_str}\n{doc.page_content[:500]}")
    return "\n\n---\n\n".join(parts) if parts else "(no context retrieved)"


def evaluate_single(
    pipeline: ResearchPipeline,
    judge_llm: LLM,
    entry: dict,
    strategy: Strategy,
) -> EvalResult:
    """Run the pipeline on a single question and evaluate the output."""
    question = entry["question"]
    question_id = entry["id"]

    logger.info("Evaluating Q%d: %r", question_id, question[:60])

    # Run the pipeline with timing
    start = time.perf_counter()
    result = pipeline.run(question=question, strategy=strategy)
    elapsed = time.perf_counter() - start

    context_str = _format_context_for_judge(result)

    # --- Faithfulness ---
    faith_score, faith_reason = _judge_score_with_reason(
        judge_llm,
        FAITHFULNESS_PROMPT.format(
            question=question, context=context_str, answer=result.answer
        ),
    )

    # --- Context Precision ---
    ctx_score, ctx_reason = _judge_score_with_reason(
        judge_llm,
        CONTEXT_PRECISION_PROMPT.format(question=question, context=context_str),
    )

    # --- Answer Relevance ---
    rel_score, rel_reason = _judge_score_with_reason(
        judge_llm,
        ANSWER_RELEVANCE_PROMPT.format(question=question, answer=result.answer),
    )

    return EvalResult(
        question_id=question_id,
        question=question,
        strategy=strategy.value,
        faithfulness=faith_score,
        context_precision=ctx_score,
        answer_relevance=rel_score,
        critic_score=result.critic_score,
        writer_confidence=result.writer_confidence,
        latency_seconds=round(elapsed, 2),
        num_sources=len(result.source_documents),
        faithfulness_reason=faith_reason,
        context_precision_reason=ctx_reason,
        answer_relevance_reason=rel_reason,
    )


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(results: List[EvalResult], strategy: str, output_path: Path) -> None:
    """Generate a markdown report from evaluation results."""
    n = len(results)
    if n == 0:
        logger.warning("No results to report.")
        return

    avg_faith = sum(r.faithfulness for r in results) / n
    avg_ctx = sum(r.context_precision for r in results) / n
    avg_rel = sum(r.answer_relevance for r in results) / n
    avg_latency = sum(r.latency_seconds for r in results) / n
    avg_critic = sum(r.critic_score for r in results if r.critic_score is not None) / max(
        sum(1 for r in results if r.critic_score is not None), 1
    )
    avg_sources = sum(r.num_sources for r in results) / n

    lines: list[str] = []
    lines.append("# 📊 Enterprise AI Research Assistant — Evaluation Report\n")
    lines.append(f"**Strategy**: `{strategy}` | **Questions evaluated**: {n}\n")
    lines.append("---\n")
    lines.append("## Aggregate Metrics\n")
    lines.append("| Metric | Score |")
    lines.append("|---|---|")
    lines.append(f"| **Faithfulness** (hallucination-free) | {avg_faith:.2f} / 1.00 |")
    lines.append(f"| **Context Precision** (retrieval quality) | {avg_ctx:.2f} / 1.00 |")
    lines.append(f"| **Answer Relevance** | {avg_rel:.2f} / 1.00 |")
    lines.append(f"| **Critic Score** (internal quality gate) | {avg_critic:.1f} / 10 |")
    lines.append(f"| **Avg Response Latency** | {avg_latency:.1f}s |")
    lines.append(f"| **Avg Sources Retrieved** | {avg_sources:.1f} |")
    lines.append("")
    lines.append("---\n")
    lines.append("## Per-Question Breakdown\n")
    lines.append(
        "| # | Question | Faith. | Ctx Prec. | Relevance | Critic | Latency |"
    )
    lines.append("|---|---|---|---|---|---|---|")

    for r in results:
        q_short = r.question[:50] + "..." if len(r.question) > 50 else r.question
        critic_str = f"{r.critic_score}/10" if r.critic_score is not None else "N/A"
        lines.append(
            f"| {r.question_id} | {q_short} | {r.faithfulness:.2f} | "
            f"{r.context_precision:.2f} | {r.answer_relevance:.2f} | "
            f"{critic_str} | {r.latency_seconds:.1f}s |"
        )

    lines.append("")
    lines.append("---\n")
    lines.append("## Detailed Evaluations\n")
    for r in results:
        lines.append(f"### Q{r.question_id}: {r.question}\n")
        lines.append(f"- **Faithfulness** ({r.faithfulness:.2f}): {r.faithfulness_reason}")
        lines.append(
            f"- **Context Precision** ({r.context_precision:.2f}): {r.context_precision_reason}"
        )
        lines.append(
            f"- **Answer Relevance** ({r.answer_relevance:.2f}): {r.answer_relevance_reason}"
        )
        lines.append(f"- **Critic Score**: {r.critic_score}/10")
        lines.append(f"- **Writer Confidence**: {r.writer_confidence}")
        lines.append(f"- **Sources Retrieved**: {r.num_sources}")
        lines.append(f"- **Latency**: {r.latency_seconds}s")
        lines.append("")

    lines.append("---\n")
    lines.append(
        "*Report generated by `tests/benchmark.py` — "
        "Enterprise AI Research Assistant evaluation pipeline.*\n"
    )

    report = "\n".join(lines)
    output_path.write_text(report, encoding="utf-8")
    logger.info("Report written to %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark the Research Assistant pipeline.")
    parser.add_argument(
        "--strategy",
        type=str,
        choices=[s.value for s in Strategy],
        default=Strategy.PLANNER.value,
        help="Retrieval strategy to benchmark (default: planner)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="metrics_report.md",
        help="Path for the output report (default: metrics_report.md)",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=None,
        help="Number of questions to evaluate (default: all)",
    )
    args = parser.parse_args()

    # Load golden dataset
    if not GOLDEN_DATASET_PATH.exists():
        logger.error("Golden dataset not found at %s", GOLDEN_DATASET_PATH)
        return

    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.questions:
        dataset = dataset[: args.questions]

    logger.info(
        "Starting benchmark: %d questions, strategy=%s", len(dataset), args.strategy
    )

    # Initialize pipeline and judge LLM
    from langchain_core.globals import set_llm_cache
    from langchain_community.cache import SQLiteCache

    set_llm_cache(SQLiteCache(database_path=str(settings.cache_dir / ".langchain.db")))

    pipeline = ResearchPipeline()
    judge_llm = LLM()  # Uses the default model for judging
    strategy = Strategy(args.strategy)

    # Run evaluations
    results: List[EvalResult] = []
    for entry in dataset:
        try:
            result = evaluate_single(pipeline, judge_llm, entry, strategy)
            results.append(result)
            logger.info(
                "  Q%d: faith=%.2f ctx=%.2f rel=%.2f critic=%s latency=%.1fs",
                result.question_id,
                result.faithfulness,
                result.context_precision,
                result.answer_relevance,
                result.critic_score,
                result.latency_seconds,
            )
        except Exception as e:
            logger.error("Failed on Q%d: %s", entry["id"], e)

    # Generate report
    output_path = Path(args.output)
    generate_report(results, args.strategy, output_path)

    # Print summary
    if results:
        n = len(results)
        print("\n" + "=" * 60)
        print("BENCHMARK SUMMARY")
        print("=" * 60)
        print(f"Strategy        : {args.strategy}")
        print(f"Questions       : {n}")
        print(f"Avg Faithfulness: {sum(r.faithfulness for r in results) / n:.2f}")
        print(f"Avg Ctx Precision: {sum(r.context_precision for r in results) / n:.2f}")
        print(f"Avg Relevance   : {sum(r.answer_relevance for r in results) / n:.2f}")
        print(f"Avg Latency     : {sum(r.latency_seconds for r in results) / n:.1f}s")
        print(f"Report          : {output_path.resolve()}")
        print("=" * 60)


if __name__ == "__main__":
    main()

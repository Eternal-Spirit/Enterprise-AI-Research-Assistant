"""
main.py

CLI entrypoint for the Research Assistant.

Examples:
    # Ingest PDFs in DATA_DIR into FAISS + BM25 (plain chunks)
    python main.py ingest

    # Ingest with M3 contextual chunk generation
    python main.py ingest --contextual

    # Ask a question using a given strategy
    python main.py ask "What is the default value of --max-pods?" --strategy hybrid
    python main.py ask "How does an Ingress controller pick a backend Pod?" --strategy contextual
    python main.py ask "Zero-downtime updates with persistent storage?" --strategy decomposition
    python main.py ask "How do I keep my cluster healthy when nodes fail?" --strategy agentic

    # Run all strategies against the same question, side by side
    # (mirrors running m0/m2/m3/m4/m5 scripts back-to-back on TEST_QUERIES)
    python main.py compare "What is the default value of --max-pods?"
"""

from __future__ import annotations

import argparse
import logging
import sys

from app.pipeline.research_pipeline import ResearchPipeline
from app.rag.ingest import run_ingest
from app.rag.retrieve import Strategy
from app.config import settings
# pyrefly: ignore [missing-import]
from langchain_core.globals import set_llm_cache
# pyrefly: ignore [missing-import]
from langchain_community.cache import SQLiteCache

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _print_result(result) -> None:
    print("\n" + "=" * 70)
    print(f"ANSWER  (strategy={result.strategy.value})")
    print("=" * 70)
    print(result.answer)

    if result.iterations is not None:
        print(f"\n(M5 agent used {result.iterations} retrieve/judge iteration(s))")

    # Agentic quality metadata (shown when Writer/Critic ran)
    if result.critic_score is not None:
        approved_str = "✓ approved" if result.critic_approved else "✗ not approved"
        print(f"\nCritic quality score : {result.critic_score}/10  ({approved_str})")
    if result.writer_confidence is not None:
        print(f"Writer confidence    : {result.writer_confidence:.0%}")

    # Planner metadata (shown when strategy=planner)
    if result.plan is not None:
        p = result.plan
        print(f"\nPlanner intent  : {p.intent}")
        print(f"Planner reason  : {p.reason}")
        flags = ", ".join(
            k for k, v in {
                "bm25": p.needs_bm25,
                "hyde": p.needs_hyde,
                "decomp": p.needs_decomposition,
                "rerank": p.needs_rerank,
            }.items() if v
        )
        print(f"Active flags    : {flags or '(none)'}")

    print("\n" + "-" * 70)
    print("SOURCES")
    print("-" * 70)
    print(result.format_sources() or "(none)")


def cmd_ingest(args: argparse.Namespace) -> None:
    run_ingest(contextual=args.contextual)


def cmd_ask(args: argparse.Namespace) -> None:
    pipeline = ResearchPipeline()
    result = pipeline.run(
        question=args.question,
        strategy=Strategy(args.strategy),
        top_k=args.top_k,
    )
    _print_result(result)


def cmd_compare(args: argparse.Namespace) -> None:
    """Run the same question through every strategy, one after another —
    the CLI equivalent of running m0/m2/m3/m4/m5 back-to-back on the same
    test query in the reference project."""
    pipeline = ResearchPipeline()
    for strategy in Strategy:
        print(f"\n\n#### Strategy: {strategy.value} ####")
        try:
            result = pipeline.run(question=args.question, strategy=strategy)
            _print_result(result)
        except FileNotFoundError as e:
            print(f"  Skipped ({e})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Research Assistant (LM Studio + LangChain RAG)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDFs into FAISS + BM25 indices")
    ingest_parser.add_argument(
        "--contextual",
        action="store_true",
        help="Generate Anthropic-style contextual chunks (M3) before embedding",
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", type=str, help="The question to ask")
    ask_parser.add_argument(
        "--strategy",
        type=str,
        choices=[s.value for s in Strategy],
        default=Strategy.HYBRID.value,
        help="Retrieval strategy to use (default: hybrid)",
    )
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of final documents to use as context (default: strategy default)",
    )
    ask_parser.set_defaults(func=cmd_ask)

    compare_parser = subparsers.add_parser(
        "compare", help="Run the same question through every strategy (M0/M2/M3/M4/M5)"
    )
    compare_parser.add_argument("question", type=str, help="The question to ask")
    compare_parser.set_defaults(func=cmd_compare)

    return parser


def main() -> None:
    set_llm_cache(SQLiteCache(database_path=str(settings.cache_dir / ".langchain.db")))

    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception:
        logger.exception("Unhandled error")
        sys.exit(1)


if __name__ == "__main__":
    main()

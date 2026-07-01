"""
app/rag/ingest.py

Ingestion pipeline. Builds BOTH the FAISS index and the BM25 index from
the same chunk set, so M2 hybrid retrieval fuses results that are
comparable/aligned — the LangChain equivalent of the reference's
`build_naive_index()`, which chunks once and passes the same node list to
both `VectorStoreIndex(nodes)` and `BM25Retriever.from_defaults(nodes=...)`.

Optionally also runs the M3 contextual-chunk generation step before
embedding, controlled by `--contextual` — equivalent to choosing between
the reference's M0/M2 `build_naive_index()` and M3's
`build_or_load_ctx_chunks()` + `chunks_to_nodes()`.

Pipeline (non-contextual / M0-M2):
    PDF -> Load Pages -> Split -> Embeddings -> FAISS
                               -> BM25

Pipeline (contextual / M3):
    PDF -> Load Pages -> Split -> Generate Context -> Prepend
                                                    -> Embeddings -> FAISS
                                                    -> BM25
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from app.config import settings
from app.rag import bm25_index, vectorstore
from app.rag.strategies.contextual import generate_contextual_chunks
from app.utils.chunking import split_documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def load_pdfs(data_dir: Path) -> List[Document]:
    """Load every PDF in data_dir into page-level Documents."""
    pdf_paths = sorted(data_dir.glob("**/*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    documents: List[Document] = []
    for pdf_path in pdf_paths:
        logger.info("Loading %s ...", pdf_path.name)
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page in pages:
            page.metadata["source"] = str(pdf_path)
        documents.extend(pages)

    logger.info("Loaded %d pages from %d PDF(s).", len(documents), len(pdf_paths))
    return documents


def _full_text_by_source(documents: List[Document]) -> Dict[str, str]:
    """Concatenate page text per source file — the 'whole document' context
    M3 needs, equivalent to the reference passing the full `doc.text` into
    `contextualize_one()`."""
    by_source: Dict[str, List[str]] = {}
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        by_source.setdefault(source, []).append(doc.page_content)
    return {source: "\n\n".join(pages) for source, pages in by_source.items()}


def run_ingest(contextual: bool = False) -> None:
    settings.ensure_dirs()

    documents = load_pdfs(settings.data_dir)
    chunks = split_documents(documents)
    logger.info("Split into %d chunks.", len(chunks))

    if contextual:
        full_text_by_source = _full_text_by_source(documents)
        chunks = generate_contextual_chunks(chunks, full_text_by_source)
        logger.info("Generated contextualized chunks for %d chunks.", len(chunks))

    # Build + save FAISS (dense)
    store = vectorstore.build_vectorstore(chunks)
    vectorstore.save_vectorstore(store)

    # Build + save BM25 (sparse) over the SAME chunk set, so M2 hybrid
    # retrieval fuses results that are aligned (same chunk_ids on both sides).
    bm25 = bm25_index.build_bm25_index(chunks)
    bm25_index.save_bm25_index(bm25)

    # Invalidate any in-process caches so a long-running server picks up
    # the freshly built indices on the next query instead of stale ones.
    vectorstore.invalidate_cache()
    bm25_index.invalidate_cache()

    logger.info("Ingestion complete. Indexed %d chunks.", len(chunks))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into FAISS + BM25 indices.")
    parser.add_argument(
        "--contextual",
        action="store_true",
        help="Generate Anthropic-style contextual chunks (M3) before embedding.",
    )
    args = parser.parse_args()
    run_ingest(contextual=args.contextual)


if __name__ == "__main__":
    main()

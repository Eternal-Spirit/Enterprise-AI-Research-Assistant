"""
tests/test_helpers.py

Unit tests for pure logic that doesn't require LM Studio, FAISS files,
or any external service to be running — safe to run in CI / offline.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document  # noqa: E402

from app.utils.helpers import dedupe_documents, doc_key, reciprocal_rank_fusion  # noqa: E402


def make_doc(content: str, chunk_id: str, source: str = "doc.pdf") -> Document:
    return Document(page_content=content, metadata={"chunk_id": chunk_id, "source": source})


def test_doc_key_stable_for_same_chunk():
    d1 = make_doc("hello", "0")
    d2 = make_doc("hello", "0")
    assert doc_key(d1) == doc_key(d2)


def test_doc_key_differs_for_different_chunks():
    d1 = make_doc("hello", "0")
    d2 = make_doc("hello", "1")
    assert doc_key(d1) != doc_key(d2)


def test_rrf_prefers_docs_ranked_highly_in_both_lists():
    a = make_doc("A", "a")
    b = make_doc("B", "b")
    c = make_doc("C", "c")

    dense = [a, b, c]   # a best
    sparse = [b, a, c]  # b best, a second

    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_n=3)
    fused_ids = [doc.metadata["chunk_id"] for doc in fused]

    # a and b should outrank c, since c is last in both lists.
    assert fused_ids.index("c") == 2


def test_rrf_includes_docs_present_in_only_one_list():
    a = make_doc("A", "a")
    b = make_doc("B", "b")  # only in dense
    c = make_doc("C", "c")  # only in sparse

    dense = [a, b]
    sparse = [a, c]

    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_n=10)
    fused_ids = {doc.metadata["chunk_id"] for doc in fused}

    assert fused_ids == {"a", "b", "c"}


def test_dedupe_documents_preserves_first_occurrence_order():
    a1 = make_doc("A", "a")
    b = make_doc("B", "b")
    a2 = make_doc("A again but same id", "a")  # same chunk_id -> same key

    deduped = dedupe_documents([a1, b, a2])
    assert len(deduped) == 2
    assert deduped[0].metadata["chunk_id"] == "a"
    assert deduped[1].metadata["chunk_id"] == "b"


if __name__ == "__main__":
    test_doc_key_stable_for_same_chunk()
    test_doc_key_differs_for_different_chunks()
    test_rrf_prefers_docs_ranked_highly_in_both_lists()
    test_rrf_includes_docs_present_in_only_one_list()
    test_dedupe_documents_preserves_first_occurrence_order()
    print("All helper tests passed.")

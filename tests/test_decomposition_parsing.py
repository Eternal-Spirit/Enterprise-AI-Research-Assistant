"""
tests/test_decomposition_parsing.py

Tests the robust JSON-array parsing logic used by
app/rag/strategies/decomposition.py (_strip_code_fence + _parse_subquestions),
which mirrors the reference project's fence-stripping in m4_decomposition.py:

    if r.startswith("```"):
        r = r.split("```")[1]
        if r.startswith("json"):
            r = r[4:]
    try:
        return json.loads(r.strip())
    except Exception:
        return [q]

No LM Studio connection required for these tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.strategies.decomposition import _parse_subquestions, _strip_code_fence  # noqa: E402


def test_parses_clean_json_array():
    raw = '["What are StatefulSets?", "How do rolling updates work?"]'
    result = _parse_subquestions(raw, fallback_question="fallback")
    assert result == ["What are StatefulSets?", "How do rolling updates work?"]


def test_parses_json_wrapped_in_markdown_fence():
    raw = '```json\n["Q1?", "Q2?"]\n```'
    result = _parse_subquestions(raw, fallback_question="fallback")
    assert result == ["Q1?", "Q2?"]


def test_parses_json_wrapped_in_plain_fence_no_json_tag():
    raw = '```\n["Q1?", "Q2?"]\n```'
    result = _parse_subquestions(raw, fallback_question="fallback")
    assert result == ["Q1?", "Q2?"]


def test_parses_json_with_preamble_text():
    raw = 'Sure! Here are the sub-questions:\n["Q1?", "Q2?", "Q3?"]'
    result = _parse_subquestions(raw, fallback_question="fallback")
    assert result == ["Q1?", "Q2?", "Q3?"]


def test_falls_back_on_garbage_output():
    raw = "I cannot help with that."
    result = _parse_subquestions(raw, fallback_question="original question")
    assert result == ["original question"]


def test_falls_back_on_empty_array():
    raw = "[]"
    result = _parse_subquestions(raw, fallback_question="original question")
    assert result == ["original question"]


def test_strips_whitespace_and_drops_empty_strings():
    raw = '["  Q1?  ", "", "Q2?"]'
    result = _parse_subquestions(raw, fallback_question="fallback")
    assert result == ["Q1?", "Q2?"]


def test_strip_code_fence_matches_reference_behavior():
    assert _strip_code_fence('```json\n["a"]\n```') == '["a"]'
    assert _strip_code_fence('["a"]') == '["a"]'


if __name__ == "__main__":
    test_parses_clean_json_array()
    test_parses_json_wrapped_in_markdown_fence()
    test_parses_json_wrapped_in_plain_fence_no_json_tag()
    test_parses_json_with_preamble_text()
    test_falls_back_on_garbage_output()
    test_falls_back_on_empty_array()
    test_strips_whitespace_and_drops_empty_strings()
    test_strip_code_fence_matches_reference_behavior()
    print("All decomposition parsing tests passed.")

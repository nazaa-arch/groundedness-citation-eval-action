"""Unit tests for groundedness_eval.parser."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from groundedness_eval.parser import (
    extract_claims,
    load_corpus,
    load_eval_cases,
    parse_citations,
    resolve_source_id,
    strip_citations,
)


class TestParser(unittest.TestCase):
    def test_parse_numeric_and_doc_citations(self) -> None:
        text = "Uptime is 99.95% [1] and pricing is $49 [doc:pricing-v2, doc:sla-1][2]."
        citations = parse_citations(text)
        self.assertEqual(citations, ("1", "doc:pricing-v2", "doc:sla-1", "2"))

    def test_ignores_markdown_links_and_non_citation_brackets(self) -> None:
        text = "See [pricing docs](https://docs.example.com) and [TBD] status [1]."
        citations = parse_citations(text)
        self.assertEqual(citations, ("1",))

    def test_strip_citations_preserves_markdown_links(self) -> None:
        text = "Refer to [guide](https://example.com) for 99.95% SLA [1]."
        self.assertEqual(
            strip_citations(text),
            "Refer to [guide](https://example.com) for 99.95% SLA.",
        )

    def test_extract_claims_protects_decimals_and_merges_trailing_citations(self) -> None:
        answer = (
            "Enterprise SLA guarantees 99.95% uptime. [1] "
            "Audit logs are kept for 365 days [doc:security]."
        )
        claims = extract_claims(answer)
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0].citations, ("1",))
        self.assertIn("99.95%", claims[0].clean_text)
        self.assertEqual(claims[1].citations, ("doc:security",))

    def test_resolve_source_id_handles_doc_prefix_aliasing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus_path = Path(tmp) / "corpus.json"
            corpus_path.write_text(
                json.dumps(
                    {
                        "documents": [
                            {"doc_id": "pricing-v2", "content": "Starter is $19."},
                            {"doc_id": "doc:sla", "content": "99.95% uptime."},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            corpus = load_corpus(corpus_path)
            self.assertIsNotNone(resolve_source_id("doc:pricing-v2", corpus))
            self.assertIsNotNone(resolve_source_id("sla", corpus))
            self.assertIsNone(resolve_source_id("doc:missing", corpus))

    def test_load_eval_cases_merges_per_case_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus_path = Path(tmp) / "corpus.json"
            cases_path = Path(tmp) / "cases.jsonl"
            corpus_path.write_text(
                json.dumps({"1": "Shared corpus document."}),
                encoding="utf-8",
            )
            cases_path.write_text(
                json.dumps(
                    {
                        "case_id": "c1",
                        "question": "Q?",
                        "answer": "Case answer [1] [2].",
                        "sources": [{"doc_id": "2", "content": "Local context."}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            shared = load_corpus(corpus_path)
            cases = load_eval_cases(cases_path, shared_corpus=shared)
            self.assertEqual(len(cases), 1)
            self.assertIn("1", cases[0].sources)
            self.assertIn("2", cases[0].sources)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for groundedness_eval.reporter."""

from __future__ import annotations

import json
import unittest

from groundedness_eval.models import EvalCase, GateThresholds, SourceDocument
from groundedness_eval.reporter import (
    render_json,
    render_markdown,
    render_sarif,
    render_text,
)
from groundedness_eval.scorer import evaluate_suite


class TestReporter(unittest.TestCase):
    def _build_mixed_report(self):
        sources = {
            "1": SourceDocument(
                doc_id="1",
                content="Standard API keys are limited to 120 requests per minute.",
            )
        }
        cases = [
            EvalCase(
                case_id="good-case",
                question="What is the API rate limit?",
                answer="Standard API keys are limited to 120 requests per minute [1].",
                sources=sources,
            ),
            EvalCase(
                case_id="bad-case",
                question="What is the burst limit?",
                answer="Burst limit is 999 requests per minute [404].",
                sources=sources,
            ),
        ]
        return evaluate_suite(
            cases,
            thresholds=GateThresholds(max_orphan_citations=0),
            cases_path="examples/eval_cases.jsonl",
        )

    def test_render_json_structure(self) -> None:
        report = self._build_mixed_report()
        parsed = json.loads(render_json(report))
        self.assertEqual(parsed["summary"]["total_cases"], 2)
        self.assertEqual(parsed["summary"]["total_orphan_citations"], 1)
        self.assertFalse(parsed["gate"]["passed"])

    def test_render_markdown_contains_table_and_flagged_claims(self) -> None:
        report = self._build_mixed_report()
        md = render_markdown(report)
        self.assertIn("Groundedness & Citation Evaluation Gate: **FAIL**", md)
        self.assertIn("| `good-case` |", md)
        self.assertIn("orphan citations: 404", md)

    def test_render_sarif_schema_and_rules(self) -> None:
        report = self._build_mixed_report()
        sarif = json.loads(render_sarif(report))
        self.assertEqual(sarif["version"], "2.1.0")
        run = sarif["runs"][0]
        self.assertEqual(run["tool"]["driver"]["name"], "groundedness-citation-eval-action")
        rule_ids = {r["ruleId"] for r in run["results"]}
        self.assertIn("CITE001", rule_ids)

    def test_render_text_mentions_gate_status(self) -> None:
        report = self._build_mixed_report()
        txt = render_text(report)
        self.assertIn("FAILED", txt)
        self.assertIn("Orphan citations", txt)


if __name__ == "__main__":
    unittest.main()

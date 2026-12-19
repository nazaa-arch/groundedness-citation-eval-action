"""Unit tests for groundedness_eval.scorer."""

from __future__ import annotations

import unittest

from groundedness_eval.models import EvalCase, GateThresholds, SourceDocument
from groundedness_eval.scorer import evaluate_case, evaluate_suite


class TestScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.sources = {
            "1": SourceDocument(
                doc_id="1",
                title="Enterprise SLA Policy",
                content=(
                    "Enterprise tier customers receive a 99.95% monthly uptime SLA guarantee. "
                    "Severity 1 incidents receive an initial response within 15 minutes."
                ),
            ),
            "doc:security": SourceDocument(
                doc_id="doc:security",
                title="Security Policy",
                content=(
                    "Audit logs are retained for 365 days and encrypted at rest using AES-256. "
                    "Customer backups are never shared across tenants."
                ),
            ),
        }

    def test_grounded_case_passes_with_high_precision(self) -> None:
        case = EvalCase(
            case_id="pass-1",
            question="What are the SLA and retention rules?",
            answer=(
                "Enterprise tier customers receive a 99.95% monthly uptime SLA guarantee [1]. "
                "Audit logs are retained for 365 days and encrypted at rest using AES-256 [doc:security]."
            ),
            sources=self.sources,
        )
        result = evaluate_case(case)
        self.assertGreaterEqual(result.mean_groundedness, 0.85)
        self.assertEqual(result.citation_precision, 1.0)
        self.assertEqual(result.claim_citation_coverage, 1.0)
        self.assertEqual(result.orphan_citations, ())
        self.assertEqual(result.contradiction_count, 0)

    def test_orphan_citation_detected_and_fails_gate(self) -> None:
        case = EvalCase(
            case_id="orphan-1",
            question="What is the SLA?",
            answer="Enterprise tier provides 99.95% uptime [99].",
            sources=self.sources,
        )
        report = evaluate_suite(
            [case],
            thresholds=GateThresholds(max_orphan_citations=0),
        )
        self.assertEqual(report.total_orphan_citations, 1)
        self.assertEqual(report.cases[0].orphan_citations, ("99",))
        self.assertEqual(report.citation_precision, 0.0)
        self.assertFalse(report.gate.passed)
        self.assertTrue(any("Orphan citations" in f for f in report.gate.failures))

    def test_numeric_contradiction_flagged(self) -> None:
        case = EvalCase(
            case_id="num-contra",
            question="What is the Severity 1 response time?",
            answer="Severity 1 incidents receive an initial response within 60 minutes [1].",
            sources=self.sources,
        )
        result = evaluate_case(case)
        self.assertEqual(result.contradiction_count, 1)
        self.assertFalse(result.claim_results[0].is_grounded)
        self.assertTrue(result.claim_results[0].contradiction_detected)
        self.assertTrue(
            any("Numeric mismatch" in r for r in result.claim_results[0].contradiction_reasons)
        )

    def test_polarity_contradiction_flagged(self) -> None:
        case = EvalCase(
            case_id="pol-contra",
            question="Are customer backups shared across tenants?",
            answer="Customer backups are always shared across tenants [doc:security].",
            sources=self.sources,
        )
        result = evaluate_case(case)
        self.assertEqual(result.contradiction_count, 1)
        self.assertTrue(result.claim_results[0].contradiction_detected)
        self.assertFalse(result.claim_results[0].citation_verified)

    def test_uncited_claim_reduces_coverage_and_groundedness(self) -> None:
        case = EvalCase(
            case_id="uncited-1",
            question="Tell me about uptime.",
            answer=(
                "Enterprise tier customers receive a 99.95% monthly uptime SLA guarantee [1]. "
                "Dedicated account managers are included for free."
            ),
            sources=self.sources,
        )
        result = evaluate_case(case)
        self.assertAlmostEqual(result.claim_citation_coverage, 0.5)
        self.assertFalse(result.claim_results[1].is_grounded)
        self.assertEqual(result.claim_results[1].groundedness_score, 0.0)


if __name__ == "__main__":
    unittest.main()

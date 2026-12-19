"""Data models for groundedness and citation traceability evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceDocument:
    """A reference document in the grounding corpus."""

    doc_id: str
    content: str
    title: str = ""
    url: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractedClaim:
    """A factual claim extracted from an LLM/RAG response with inline citations."""

    index: int
    raw_text: str
    clean_text: str
    citations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalCase:
    """A single RAG/agent evaluation case."""

    case_id: str
    answer: str
    question: str = ""
    sources: dict[str, SourceDocument] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClaimEvaluation:
    """Evaluation scores and diagnostics for a single extracted claim."""

    claim: ExtractedClaim
    groundedness_score: float
    token_overlap: float
    bigram_overlap: float
    numeric_consistency: float
    valid_citations: tuple[str, ...]
    orphan_citations: tuple[str, ...]
    supporting_citations: tuple[str, ...]
    is_grounded: bool
    citation_verified: bool
    contradiction_detected: bool
    contradiction_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["claim"] = self.claim.to_dict()
        return data


@dataclass(frozen=True)
class CaseResult:
    """Aggregated groundedness and citation metrics for one evaluation case."""

    case_id: str
    question: str
    claim_results: tuple[ClaimEvaluation, ...]
    mean_groundedness: float
    grounded_claim_rate: float
    citation_precision: float
    claim_citation_coverage: float
    orphan_citations: tuple[str, ...]
    contradiction_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "question": self.question,
            "mean_groundedness": round(self.mean_groundedness, 4),
            "grounded_claim_rate": round(self.grounded_claim_rate, 4),
            "citation_precision": round(self.citation_precision, 4),
            "claim_citation_coverage": round(self.claim_citation_coverage, 4),
            "orphan_citations": list(self.orphan_citations),
            "contradiction_count": self.contradiction_count,
            "claim_results": [c.to_dict() for c in self.claim_results],
        }


@dataclass(frozen=True)
class GateThresholds:
    """CI/CD release gate thresholds."""

    min_groundedness: float = 0.70
    min_citation_precision: float = 0.80
    min_claim_coverage: float = 0.75
    max_orphan_citations: int = 0
    max_contradictions: int = 0
    claim_grounding_threshold: float = 0.45

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateResult:
    """Pass/fail status and breach explanations for CI/CD gating."""

    passed: bool
    failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class EvalReport:
    """Complete evaluation suite report."""

    cases: tuple[CaseResult, ...]
    thresholds: GateThresholds
    gate: GateResult
    total_cases: int
    total_claims: int
    mean_groundedness: float
    grounded_claim_rate: float
    citation_precision: float
    claim_citation_coverage: float
    total_orphan_citations: int
    total_contradictions: int
    cases_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "total_cases": self.total_cases,
                "total_claims": self.total_claims,
                "mean_groundedness": round(self.mean_groundedness, 4),
                "grounded_claim_rate": round(self.grounded_claim_rate, 4),
                "citation_precision": round(self.citation_precision, 4),
                "claim_citation_coverage": round(self.claim_citation_coverage, 4),
                "total_orphan_citations": self.total_orphan_citations,
                "total_contradictions": self.total_contradictions,
            },
            "thresholds": self.thresholds.to_dict(),
            "gate": self.gate.to_dict(),
            "cases_path": self.cases_path,
            "cases": [c.to_dict() for c in self.cases],
        }

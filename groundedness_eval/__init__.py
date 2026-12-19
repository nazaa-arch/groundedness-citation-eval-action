"""Groundedness & Citation CI/CD Evaluation package."""

__version__ = "0.1.0"

from groundedness_eval.models import (
    CaseResult,
    ClaimEvaluation,
    EvalCase,
    EvalReport,
    ExtractedClaim,
    GateResult,
    GateThresholds,
    SourceDocument,
)
from groundedness_eval.parser import (
    extract_claims,
    load_corpus,
    load_eval_cases,
    parse_citations,
)
from groundedness_eval.reporter import (
    render_json,
    render_markdown,
    render_sarif,
    render_text,
)
from groundedness_eval.scorer import evaluate_case, evaluate_gate, evaluate_suite

__all__ = [
    "CaseResult",
    "ClaimEvaluation",
    "EvalCase",
    "EvalReport",
    "ExtractedClaim",
    "GateResult",
    "GateThresholds",
    "SourceDocument",
    "evaluate_case",
    "evaluate_gate",
    "evaluate_suite",
    "extract_claims",
    "load_corpus",
    "load_eval_cases",
    "parse_citations",
    "render_json",
    "render_markdown",
    "render_sarif",
    "render_text",
]

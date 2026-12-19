"""Command-line interface for Groundedness & Citation CI/CD Evaluation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from groundedness_eval.models import GateThresholds
from groundedness_eval.parser import load_corpus, load_eval_cases
from groundedness_eval.reporter import (
    render_json,
    render_markdown,
    render_sarif,
    render_text,
)
from groundedness_eval.scorer import evaluate_suite


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="groundedness-eval",
        description=(
            "Evaluate RAG/agent responses for groundedness, citation traceability, "
            "orphan citations, and contradictions as a CI/CD release gate."
        ),
    )
    parser.add_argument(
        "--cases",
        required=True,
        help="Path to JSONL or JSON file containing RAG/agent evaluation cases.",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Optional path to shared JSON or JSONL source corpus file.",
    )
    parser.add_argument(
        "--min-groundedness",
        type=float,
        default=0.70,
        help="Minimum required mean groundedness score in [0.0, 1.0] (default: 0.70).",
    )
    parser.add_argument(
        "--min-citation-precision",
        type=float,
        default=0.80,
        help="Minimum required citation precision in [0.0, 1.0] (default: 0.80).",
    )
    parser.add_argument(
        "--min-claim-coverage",
        type=float,
        default=0.75,
        help="Minimum required fraction of claims with valid citations (default: 0.75).",
    )
    parser.add_argument(
        "--max-orphan-citations",
        type=int,
        default=0,
        help="Maximum allowed orphan/dangling inline citations (default: 0).",
    )
    parser.add_argument(
        "--max-contradictions",
        type=int,
        default=0,
        help="Maximum allowed claim-vs-source contradictions (default: 0).",
    )
    parser.add_argument(
        "--claim-threshold",
        type=float,
        default=0.45,
        help="Per-claim groundedness threshold in [0.0, 1.0] (default: 0.45).",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json", "markdown", "sarif"),
        default="text",
        help="Primary stdout report format (default: text).",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional file path to write JSON evaluation report.",
    )
    parser.add_argument(
        "--output-markdown",
        default=None,
        help="Optional file path to write Markdown PR/step summary.",
    )
    parser.add_argument(
        "--output-sarif",
        default=None,
        help="Optional file path to write SARIF 2.1.0 report.",
    )
    parser.add_argument(
        "--github-step-summary",
        action="store_true",
        help="Append Markdown summary to GITHUB_STEP_SUMMARY when running in GitHub Actions.",
    )
    parser.add_argument(
        "--no-fail-on-gate",
        action="store_true",
        help="Always exit 0 even when CI/CD gate thresholds fail.",
    )
    return parser


def _write_output(path_str: str, content: str, append: bool = False) -> None:
    target = Path(path_str)
    target.parent.mkdir(parents=True, exist_ok=True)
    if append and target.exists():
        existing = target.read_text(encoding="utf-8")
        separator = "" if existing.endswith("\n") or not existing else "\n"
        target.write_text(f"{existing}{separator}{content}\n", encoding="utf-8")
    else:
        target.write_text(f"{content}\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code (0=pass, 1=gate fail, 2=input error)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        shared_corpus = load_corpus(args.corpus) if args.corpus else {}
        cases = load_eval_cases(args.cases, shared_corpus=shared_corpus)
    except (OSError, ValueError) as exc:
        print(f"Error loading evaluation inputs: {exc}", file=sys.stderr)
        return 2

    thresholds = GateThresholds(
        min_groundedness=args.min_groundedness,
        min_citation_precision=args.min_citation_precision,
        min_claim_coverage=args.min_claim_coverage,
        max_orphan_citations=args.max_orphan_citations,
        max_contradictions=args.max_contradictions,
        claim_grounding_threshold=args.claim_threshold,
    )
    report = evaluate_suite(cases, thresholds=thresholds, cases_path=args.cases)

    renderers = {
        "text": render_text,
        "json": render_json,
        "markdown": render_markdown,
        "sarif": render_sarif,
    }
    print(renderers[args.format](report))

    if args.output_json:
        _write_output(args.output_json, render_json(report))
    if args.output_markdown:
        _write_output(args.output_markdown, render_markdown(report))
    if args.output_sarif:
        _write_output(args.output_sarif, render_sarif(report))

    if args.github_step_summary:
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            _write_output(summary_path, render_markdown(report), append=True)

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        output_lines = "\n".join(
            [
                f"gate_passed={'true' if report.gate.passed else 'false'}",
                f"mean_groundedness={report.mean_groundedness:.4f}",
                f"citation_precision={report.citation_precision:.4f}",
                f"claim_citation_coverage={report.claim_citation_coverage:.4f}",
                f"orphan_citations={report.total_orphan_citations}",
                f"contradictions={report.total_contradictions}",
            ]
        )
        _write_output(github_output, output_lines, append=True)

    if not report.gate.passed and not args.no_fail_on_gate:
        return 1
    return 0

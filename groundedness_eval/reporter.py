"""Reporters for JSON, Markdown PR/Step Summary, SARIF-like, and CLI text output."""

from __future__ import annotations

import json

from groundedness_eval import __version__
from groundedness_eval.models import EvalReport


def render_json(report: EvalReport, indent: int = 2) -> str:
    """Serialize an EvalReport into formatted JSON."""
    return json.dumps(report.to_dict(), indent=indent)


def render_text(report: EvalReport) -> str:
    """Render a concise terminal summary of the evaluation report."""
    status = "PASSED" if report.gate.passed else "FAILED"
    lines = [
        f"Groundedness & Citation Eval Gate: {status}",
        f"  Cases evaluated       : {report.total_cases}",
        f"  Claims evaluated      : {report.total_claims}",
        f"  Mean groundedness     : {report.mean_groundedness:.2%} (min {report.thresholds.min_groundedness:.2%})",
        f"  Grounded claim rate   : {report.grounded_claim_rate:.2%}",
        f"  Citation precision    : {report.citation_precision:.2%} (min {report.thresholds.min_citation_precision:.2%})",
        f"  Claim citation cover  : {report.claim_citation_coverage:.2%} (min {report.thresholds.min_claim_coverage:.2%})",
        f"  Orphan citations      : {report.total_orphan_citations} (max {report.thresholds.max_orphan_citations})",
        f"  Contradictions        : {report.total_contradictions} (max {report.thresholds.max_contradictions})",
    ]
    if report.gate.failures:
        lines.append("Gate failures:")
        for failure in report.gate.failures:
            lines.append(f"  - {failure}")
    return "\n".join(lines)


def render_markdown(report: EvalReport) -> str:
    """Render a Markdown report suitable for GitHub Actions Step Summaries or PR comments."""
    badge = "PASS" if report.gate.passed else "FAIL"
    status_icon = "✅" if report.gate.passed else "❌"
    lines = [
        f"## {status_icon} Groundedness & Citation Evaluation Gate: **{badge}**",
        "",
        "| Metric | Value | Threshold | Status |",
        "| --- | ---: | ---: | :---: |",
        f"| Mean Groundedness | {report.mean_groundedness:.1%} | >= {report.thresholds.min_groundedness:.1%} | {'✅' if report.mean_groundedness >= report.thresholds.min_groundedness else '❌'} |",
        f"| Citation Precision | {report.citation_precision:.1%} | >= {report.thresholds.min_citation_precision:.1%} | {'✅' if report.citation_precision >= report.thresholds.min_citation_precision else '❌'} |",
        f"| Claim Citation Coverage | {report.claim_citation_coverage:.1%} | >= {report.thresholds.min_claim_coverage:.1%} | {'✅' if report.claim_citation_coverage >= report.thresholds.min_claim_coverage else '❌'} |",
        f"| Orphan Citations | {report.total_orphan_citations} | <= {report.thresholds.max_orphan_citations} | {'✅' if report.total_orphan_citations <= report.thresholds.max_orphan_citations else '❌'} |",
        f"| Contradictions | {report.total_contradictions} | <= {report.thresholds.max_contradictions} | {'✅' if report.total_contradictions <= report.thresholds.max_contradictions else '❌'} |",
        f"| Grounded Claim Rate | {report.grounded_claim_rate:.1%} | - | ℹ️ |",
        "",
    ]

    if report.gate.failures:
        lines.append("### Gate Breaches")
        for failure in report.gate.failures:
            lines.append(f"- {failure}")
        lines.append("")

    lines.extend(
        [
            "### Case Breakdown",
            "",
            "| Case ID | Claims | Mean Groundedness | Citation Precision | Orphans | Contradictions |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for case in report.cases:
        lines.append(
            f"| `{case.case_id}` | {len(case.claim_results)} | "
            f"{case.mean_groundedness:.1%} | {case.citation_precision:.1%} | "
            f"{len(case.orphan_citations)} | {case.contradiction_count} |"
        )

    flagged: list[str] = []
    for case in report.cases:
        for ce in case.claim_results:
            if not ce.is_grounded or ce.orphan_citations or ce.contradiction_detected:
                issues: list[str] = []
                if ce.orphan_citations:
                    issues.append(f"orphan citations: {', '.join(ce.orphan_citations)}")
                if ce.contradiction_detected:
                    issues.append("; ".join(ce.contradiction_reasons))
                if not ce.is_grounded and not ce.contradiction_detected:
                    issues.append(f"low groundedness ({ce.groundedness_score:.2f})")
                flagged.append(
                    f"- **`{case.case_id}` claim #{ce.claim.index}**: {ce.claim.raw_text} — _{'; '.join(issues)}_"
                )

    if flagged:
        lines.extend(["", "### Flagged Claims", *flagged])

    return "\n".join(lines)


def render_sarif(report: EvalReport, indent: int = 2) -> str:
    """Render a SARIF 2.1.0-compatible JSON summary for code scanning / CI annotations."""
    artifact_uri = report.cases_path or "eval_cases.jsonl"
    rules = [
        {
            "id": "GRND001",
            "name": "UngroundedClaim",
            "shortDescription": {"text": "Claim lacks sufficient grounding in cited sources"},
            "defaultConfiguration": {"level": "warning"},
        },
        {
            "id": "CITE001",
            "name": "OrphanCitation",
            "shortDescription": {"text": "Inline citation does not resolve to any source document"},
            "defaultConfiguration": {"level": "error"},
        },
        {
            "id": "CONTRA001",
            "name": "SourceContradiction",
            "shortDescription": {"text": "Claim contradicts its cited source document"},
            "defaultConfiguration": {"level": "error"},
        },
    ]

    results: list[dict] = []
    for case_idx, case in enumerate(report.cases, start=1):
        for ce in case.claim_results:
            location = {
                "physicalLocation": {
                    "artifactLocation": {"uri": artifact_uri},
                    "region": {"startLine": case_idx},
                },
                "logicalLocations": [
                    {
                        "name": f"{case.case_id}#claim-{ce.claim.index}",
                        "kind": "claim",
                    }
                ],
            }

            if ce.orphan_citations:
                results.append(
                    {
                        "ruleId": "CITE001",
                        "level": "error",
                        "message": {
                            "text": (
                                f"[{case.case_id}] Claim #{ce.claim.index} references orphan "
                                f"citation(s): {', '.join(ce.orphan_citations)}"
                            )
                        },
                        "locations": [location],
                    }
                )

            if ce.contradiction_detected:
                results.append(
                    {
                        "ruleId": "CONTRA001",
                        "level": "error",
                        "message": {
                            "text": (
                                f"[{case.case_id}] Claim #{ce.claim.index} contradicts cited source: "
                                + "; ".join(ce.contradiction_reasons)
                            )
                        },
                        "locations": [location],
                    }
                )
            elif not ce.is_grounded:
                results.append(
                    {
                        "ruleId": "GRND001",
                        "level": "warning",
                        "message": {
                            "text": (
                                f"[{case.case_id}] Claim #{ce.claim.index} groundedness score "
                                f"{ce.groundedness_score:.2f} is below threshold "
                                f"{report.thresholds.claim_grounding_threshold:.2f}"
                            )
                        },
                        "locations": [location],
                    }
                )

    sarif_doc = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "groundedness-citation-eval-action",
                        "version": __version__,
                        "rules": rules,
                    }
                },
                "results": results,
                "properties": {
                    "gatePassed": report.gate.passed,
                    "gateFailures": list(report.gate.failures),
                    "meanGroundedness": round(report.mean_groundedness, 4),
                    "citationPrecision": round(report.citation_precision, 4),
                    "claimCitationCoverage": round(report.claim_citation_coverage, 4),
                },
            }
        ],
    }
    return json.dumps(sarif_doc, indent=indent)

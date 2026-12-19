"""Groundedness scoring, citation verification, contradiction detection, and gate checks."""

from __future__ import annotations

import re
from typing import Iterable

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
from groundedness_eval.parser import extract_claims, resolve_source_id

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "we",
        "you",
        "your",
        "they",
        "can",
        "also",
        "only",
        "all",
        "per",
    }
)

_NEGATION_TOKENS = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "neither",
        "nor",
        "cannot",
        "cant",
        "can't",
        "wont",
        "won't",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "without",
        "lack",
        "lacks",
    }
)

_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("allow", "prohibit"),
    ("allowed", "prohibited"),
    ("allow", "forbid"),
    ("allowed", "forbidden"),
    ("enable", "disable"),
    ("enabled", "disabled"),
    ("include", "exclude"),
    ("included", "excluded"),
    ("increase", "decrease"),
    ("increased", "decreased"),
    ("required", "optional"),
    ("mandatory", "optional"),
    ("encrypted", "unencrypted"),
    ("public", "private"),
    ("supported", "unsupported"),
    ("available", "unavailable"),
    ("always", "never"),
    ("true", "false"),
    ("free", "paid"),
)

_TOKEN_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?|[a-z0-9]+(?:[-'][a-z0-9]+)*")
_NUMBER_RE = re.compile(
    r"(?P<prefix>\$)?(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)(?P<suffix>%|ms|s|gb|mb|tb|kb)?\b",
    re.IGNORECASE,
)
_UNIT_WORDS = frozenset(
    {
        "%",
        "percent",
        "$",
        "usd",
        "ms",
        "second",
        "seconds",
        "minute",
        "minutes",
        "hour",
        "hours",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "gb",
        "mb",
        "tb",
        "kb",
        "users",
        "requests",
    }
)


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text into normalized lowercase words and numeric tokens."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not remove_stopwords:
        return tokens
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered if filtered else tokens


def _bigrams(tokens: Iterable[str]) -> set[tuple[str, str]]:
    seq = list(tokens)
    if len(seq) < 2:
        return set()
    return {(seq[i], seq[i + 1]) for i in range(len(seq) - 1)}


def _parse_number_mentions(text: str) -> list[tuple[float, str, list[str]]]:
    """Extract numeric mentions with normalized float value, unit hint, and nearby words."""
    tokens = tokenize(text, remove_stopwords=False)
    mentions: list[tuple[float, str, list[str]]] = []
    for idx, tok in enumerate(tokens):
        match = _NUMBER_RE.fullmatch(tok)
        if not match:
            continue
        raw_num = match.group("num").replace(",", "")
        try:
            value = float(raw_num)
        except ValueError:
            continue
        unit = (match.group("prefix") or match.group("suffix") or "").lower()
        window_start = max(0, idx - 3)
        window_end = min(len(tokens), idx + 4)
        neighbors = [
            tokens[j]
            for j in range(window_start, window_end)
            if j != idx and tokens[j] not in _STOPWORDS
        ]
        if not unit:
            for neighbor in neighbors:
                if neighbor in _UNIT_WORDS:
                    unit = neighbor.rstrip("s") if neighbor.endswith("s") and len(neighbor) > 2 else neighbor
                    break
        mentions.append((value, unit, neighbors))
    return mentions


def _numbers_match(val_a: float, val_b: float) -> bool:
    return abs(val_a - val_b) <= 1e-6


def _compute_numeric_consistency(claim_text: str, source_text: str) -> tuple[float, bool]:
    """Return (numeric_consistency_score, has_numbers)."""
    claim_nums = _parse_number_mentions(claim_text)
    if not claim_nums:
        return 1.0, False
    source_nums = _parse_number_mentions(source_text)
    if not source_nums:
        return 0.0, True

    matched = 0
    for c_val, _, _ in claim_nums:
        if any(_numbers_match(c_val, s_val) for s_val, _, _ in source_nums):
            matched += 1
    return matched / len(claim_nums), True


def _split_source_sentences(text: str) -> list[str]:
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def detect_contradictions(
    claim_text: str, source_docs: list[SourceDocument]
) -> tuple[str, ...]:
    """Flag numeric conflicts and polarity/antonym contradictions against cited sources."""
    if not source_docs:
        return ()

    combined_text = " ".join(f"{doc.title} {doc.content}".strip() for doc in source_docs)
    reasons: list[str] = []

    # 1. Numeric contradiction: claim has a number absent from cited sources while
    #    a cited source contains a conflicting number in a matching unit/context.
    claim_nums = _parse_number_mentions(claim_text)
    source_nums = _parse_number_mentions(combined_text)
    if claim_nums and source_nums:
        for c_val, c_unit, c_neighbors in claim_nums:
            if any(_numbers_match(c_val, s_val) for s_val, _, _ in source_nums):
                continue
            c_neighbor_set = set(c_neighbors) - _NEGATION_TOKENS
            for s_val, s_unit, s_neighbors in source_nums:
                same_unit = bool(c_unit and s_unit and c_unit == s_unit)
                shared_context = bool(c_neighbor_set & set(s_neighbors))
                if same_unit or shared_context:
                    reasons.append(
                        f"Numeric mismatch: claim states {c_val:g}{c_unit}, "
                        f"cited source states {s_val:g}{s_unit}"
                    )
                    break

    # 2. Polarity / antonym contradiction against best-matching source sentence.
    claim_tokens_all = set(tokenize(claim_text, remove_stopwords=False))
    claim_content = set(tokenize(claim_text, remove_stopwords=True)) - _NEGATION_TOKENS
    claim_has_neg = bool(claim_tokens_all & _NEGATION_TOKENS)

    best_sentence = ""
    best_overlap = 0
    for doc in source_docs:
        for sentence in _split_source_sentences(f"{doc.title}. {doc.content}"):
            sent_content = set(tokenize(sentence, remove_stopwords=True)) - _NEGATION_TOKENS
            overlap = len(claim_content & sent_content)
            if overlap > best_overlap:
                best_overlap = overlap
                best_sentence = sentence

    if best_sentence and best_overlap >= 2:
        sent_tokens_all = set(tokenize(best_sentence, remove_stopwords=False))
        sent_has_neg = bool(sent_tokens_all & _NEGATION_TOKENS)
        if claim_has_neg != sent_has_neg:
            reasons.append(
                "Polarity contradiction: negation mismatch with cited source statement"
            )
        for pos, neg in _ANTONYM_PAIRS:
            if (pos in claim_tokens_all and neg in sent_tokens_all) or (
                neg in claim_tokens_all and pos in sent_tokens_all
            ):
                reasons.append(
                    f"Antonym contradiction: claim and cited source conflict on '{pos}' vs '{neg}'"
                )
                break

    # Deduplicate preserving order
    return tuple(dict.fromkeys(reasons))


def _score_against_text(claim_text: str, source_text: str) -> tuple[float, float, float, float]:
    """Compute (groundedness_score, token_overlap, bigram_overlap, numeric_consistency)."""
    claim_content = tokenize(claim_text, remove_stopwords=True)
    source_content = set(tokenize(source_text, remove_stopwords=True))

    if not claim_content:
        return 0.0, 0.0, 0.0, 1.0

    claim_content_set = set(claim_content)
    token_overlap = len(claim_content_set & source_content) / len(claim_content_set)

    claim_all = tokenize(claim_text, remove_stopwords=False)
    source_all = tokenize(source_text, remove_stopwords=False)
    claim_bg = _bigrams(claim_all)
    if claim_bg:
        source_bg = _bigrams(source_all)
        bigram_overlap = len(claim_bg & source_bg) / len(claim_bg)
    else:
        bigram_overlap = token_overlap

    numeric_consistency, has_numbers = _compute_numeric_consistency(claim_text, source_text)
    if has_numbers:
        groundedness = (
            0.45 * token_overlap
            + 0.25 * bigram_overlap
            + 0.30 * numeric_consistency
        )
    else:
        groundedness = 0.65 * token_overlap + 0.35 * bigram_overlap

    return groundedness, token_overlap, bigram_overlap, numeric_consistency


def evaluate_claim(
    claim: ExtractedClaim,
    sources: dict[str, SourceDocument],
    claim_grounding_threshold: float = 0.45,
) -> ClaimEvaluation:
    """Evaluate a single extracted claim against its cited sources."""
    valid_citations: list[str] = []
    orphan_citations: list[str] = []
    cited_docs: list[SourceDocument] = []

    for cid in claim.citations:
        doc = resolve_source_id(cid, sources)
        if doc is None:
            orphan_citations.append(cid)
        else:
            valid_citations.append(cid)
            cited_docs.append(doc)

    if not cited_docs:
        return ClaimEvaluation(
            claim=claim,
            groundedness_score=0.0,
            token_overlap=0.0,
            bigram_overlap=0.0,
            numeric_consistency=0.0 if _parse_number_mentions(claim.clean_text) else 1.0,
            valid_citations=tuple(valid_citations),
            orphan_citations=tuple(orphan_citations),
            supporting_citations=(),
            is_grounded=False,
            citation_verified=False,
            contradiction_detected=False,
            contradiction_reasons=(),
        )

    combined_source_text = "\n".join(
        f"{doc.title} {doc.content}".strip() for doc in cited_docs
    )
    score, tok_ov, bg_ov, num_cons = _score_against_text(
        claim.clean_text, combined_source_text
    )

    supporting: list[str] = []
    for cid, doc in zip(valid_citations, cited_docs):
        doc_text = f"{doc.title} {doc.content}".strip()
        indiv_score, indiv_tok, _, _ = _score_against_text(claim.clean_text, doc_text)
        if indiv_score >= 0.25 or indiv_tok >= 0.25:
            supporting.append(cid)

    contradictions = detect_contradictions(claim.clean_text, cited_docs)
    contradiction_detected = len(contradictions) > 0
    if contradiction_detected:
        score = min(score, 0.25)

    is_grounded = (score >= claim_grounding_threshold) and not contradiction_detected
    citation_verified = (
        len(valid_citations) > 0
        and len(orphan_citations) == 0
        and len(supporting) == len(valid_citations)
        and is_grounded
    )

    return ClaimEvaluation(
        claim=claim,
        groundedness_score=round(score, 4),
        token_overlap=round(tok_ov, 4),
        bigram_overlap=round(bg_ov, 4),
        numeric_consistency=round(num_cons, 4),
        valid_citations=tuple(valid_citations),
        orphan_citations=tuple(orphan_citations),
        supporting_citations=tuple(supporting),
        is_grounded=is_grounded,
        citation_verified=citation_verified,
        contradiction_detected=contradiction_detected,
        contradiction_reasons=contradictions,
    )


def evaluate_case(
    case: EvalCase,
    thresholds: GateThresholds | None = None,
) -> CaseResult:
    """Evaluate all claims in a single RAG/agent evaluation case."""
    cfg = thresholds or GateThresholds()
    claims = extract_claims(case.answer)
    claim_results = tuple(
        evaluate_claim(
            claim,
            case.sources,
            claim_grounding_threshold=cfg.claim_grounding_threshold,
        )
        for claim in claims
    )

    if not claim_results:
        return CaseResult(
            case_id=case.case_id,
            question=case.question,
            claim_results=(),
            mean_groundedness=0.0,
            grounded_claim_rate=0.0,
            citation_precision=0.0,
            claim_citation_coverage=0.0,
            orphan_citations=(),
            contradiction_count=0,
        )

    mean_groundedness = sum(c.groundedness_score for c in claim_results) / len(claim_results)
    grounded_claim_rate = sum(1 for c in claim_results if c.is_grounded) / len(claim_results)

    total_citations = sum(len(c.claim.citations) for c in claim_results)
    supporting_citations = sum(
        len(c.supporting_citations) if not c.contradiction_detected else 0
        for c in claim_results
    )
    if total_citations > 0:
        citation_precision = supporting_citations / total_citations
    else:
        citation_precision = 0.0

    claims_with_valid_citations = sum(
        1 for c in claim_results if len(c.valid_citations) > 0 and len(c.orphan_citations) == 0
    )
    claim_citation_coverage = claims_with_valid_citations / len(claim_results)

    orphan_list: list[str] = []
    for c in claim_results:
        orphan_list.extend(c.orphan_citations)

    contradiction_count = sum(1 for c in claim_results if c.contradiction_detected)

    return CaseResult(
        case_id=case.case_id,
        question=case.question,
        claim_results=claim_results,
        mean_groundedness=mean_groundedness,
        grounded_claim_rate=grounded_claim_rate,
        citation_precision=citation_precision,
        claim_citation_coverage=claim_citation_coverage,
        orphan_citations=tuple(orphan_list),
        contradiction_count=contradiction_count,
    )


def evaluate_gate(
    *,
    mean_groundedness: float,
    citation_precision: float,
    claim_citation_coverage: float,
    total_orphan_citations: int,
    total_contradictions: int,
    thresholds: GateThresholds,
) -> GateResult:
    """Compare suite metrics against CI/CD release gate thresholds."""
    failures: list[str] = []
    if mean_groundedness < thresholds.min_groundedness:
        failures.append(
            f"Mean groundedness {mean_groundedness:.2%} is below minimum {thresholds.min_groundedness:.2%}"
        )
    if citation_precision < thresholds.min_citation_precision:
        failures.append(
            f"Citation precision {citation_precision:.2%} is below minimum {thresholds.min_citation_precision:.2%}"
        )
    if claim_citation_coverage < thresholds.min_claim_coverage:
        failures.append(
            f"Claim citation coverage {claim_citation_coverage:.2%} is below minimum {thresholds.min_claim_coverage:.2%}"
        )
    if total_orphan_citations > thresholds.max_orphan_citations:
        failures.append(
            f"Orphan citations ({total_orphan_citations}) exceed maximum allowed ({thresholds.max_orphan_citations})"
        )
    if total_contradictions > thresholds.max_contradictions:
        failures.append(
            f"Contradictions ({total_contradictions}) exceed maximum allowed ({thresholds.max_contradictions})"
        )
    return GateResult(passed=len(failures) == 0, failures=tuple(failures))


def evaluate_suite(
    cases: Iterable[EvalCase],
    thresholds: GateThresholds | None = None,
    cases_path: str = "",
) -> EvalReport:
    """Run evaluation across all cases and produce a gated EvalReport."""
    cfg = thresholds or GateThresholds()
    case_results = tuple(evaluate_case(case, thresholds=cfg) for case in cases)

    all_claims = [cr for case in case_results for cr in case.claim_results]
    total_cases = len(case_results)
    total_claims = len(all_claims)

    if total_claims > 0:
        mean_groundedness = sum(c.groundedness_score for c in all_claims) / total_claims
        grounded_claim_rate = sum(1 for c in all_claims if c.is_grounded) / total_claims
        total_cites = sum(len(c.claim.citations) for c in all_claims)
        total_supporting = sum(
            len(c.supporting_citations) if not c.contradiction_detected else 0
            for c in all_claims
        )
        citation_precision = (total_supporting / total_cites) if total_cites > 0 else 0.0
        covered_claims = sum(
            1 for c in all_claims if len(c.valid_citations) > 0 and len(c.orphan_citations) == 0
        )
        claim_citation_coverage = covered_claims / total_claims
    else:
        mean_groundedness = 0.0
        grounded_claim_rate = 0.0
        citation_precision = 0.0
        claim_citation_coverage = 0.0

    total_orphans = sum(len(c.orphan_citations) for c in case_results)
    total_contradictions = sum(c.contradiction_count for c in case_results)

    gate = evaluate_gate(
        mean_groundedness=mean_groundedness,
        citation_precision=citation_precision,
        claim_citation_coverage=claim_citation_coverage,
        total_orphan_citations=total_orphans,
        total_contradictions=total_contradictions,
        thresholds=cfg,
    )

    return EvalReport(
        cases=case_results,
        thresholds=cfg,
        gate=gate,
        total_cases=total_cases,
        total_claims=total_claims,
        mean_groundedness=mean_groundedness,
        grounded_claim_rate=grounded_claim_rate,
        citation_precision=citation_precision,
        claim_citation_coverage=claim_citation_coverage,
        total_orphan_citations=total_orphans,
        total_contradictions=total_contradictions,
        cases_path=cases_path,
    )

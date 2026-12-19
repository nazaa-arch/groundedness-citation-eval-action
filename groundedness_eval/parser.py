"""Parsing utilities for claims, inline citations, corpora, and evaluation cases."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from groundedness_eval.models import EvalCase, ExtractedClaim, SourceDocument

# Matches bracketed citations like [1], [1, 2], [doc:sla-v2], [doc:a, doc:b]
# without matching markdown links such as [label](https://example.com).
_CITATION_ITEM_RE = re.compile(r"^(?:\d+|doc:[A-Za-z0-9._:/-]+)$", re.IGNORECASE)
_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]]+)\](?!\()")

# Sentence boundary regex avoiding decimals (99.9) and common abbreviations.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[`]|$)|\n+")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_LEADING_ONLY_CITATIONS_RE = re.compile(
    r"^(?:\s*\[[^\[\]]+\]\s*)+[.!?]*$"
)
_POST_PUNCT_CITATION_RE = re.compile(
    r"([.!?])\s+((?:\[(?:\d+|doc:[A-Za-z0-9._:/-]+)(?:\s*[,;]\s*(?:\d+|doc:[A-Za-z0-9._:/-]+))*\](?!\()\s*)+)"
)


def parse_citations(text: str) -> tuple[str, ...]:
    """Extract ordered, deduplicated inline citation IDs from text.

    Supports numeric citations like ``[1]``, ``[1, 2]``, ``[1][2]`` and
    named document citations like ``[doc:pricing-v2]``.
    """
    seen: dict[str, None] = {}
    for match in _BRACKET_GROUP_RE.finditer(text):
        raw_group = match.group(1).strip()
        parts = [part.strip() for part in re.split(r"[,;]", raw_group) if part.strip()]
        if not parts:
            continue
        if all(_CITATION_ITEM_RE.match(part) for part in parts):
            for part in parts:
                seen.setdefault(part, None)
    return tuple(seen.keys())


def strip_citations(text: str) -> str:
    """Remove valid inline citation brackets from a claim to leave plain prose."""

    def _replace(match: re.Match[str]) -> str:
        raw_group = match.group(1).strip()
        parts = [part.strip() for part in re.split(r"[,;]", raw_group) if part.strip()]
        if parts and all(_CITATION_ITEM_RE.match(part) for part in parts):
            return ""
        return match.group(0)

    cleaned = _BRACKET_GROUP_RE.sub(_replace, text)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def resolve_source_id(
    citation_id: str, sources: dict[str, SourceDocument]
) -> SourceDocument | None:
    """Resolve a citation identifier against a source dictionary.

    Handles exact matches as well as ``doc:<id>`` <-> ``<id>`` aliasing.
    """
    if citation_id in sources:
        return sources[citation_id]
    lower = citation_id.lower()
    if lower.startswith("doc:"):
        bare = citation_id[4:]
        if bare in sources:
            return sources[bare]
    else:
        prefixed = f"doc:{citation_id}"
        if prefixed in sources:
            return sources[prefixed]
    return None


def _is_citation_only_fragment(fragment: str) -> bool:
    if not _LEADING_ONLY_CITATIONS_RE.match(fragment.strip()):
        return False
    return len(parse_citations(fragment)) > 0


def extract_claims(answer: str) -> tuple[ExtractedClaim, ...]:
    """Split an answer into individual factual claims with inline citations."""
    if not answer or not answer.strip():
        return ()

    raw_fragments: list[str] = []
    for block in answer.splitlines():
        stripped_block = _BULLET_PREFIX_RE.sub("", block).strip()
        if not stripped_block:
            continue
        # Split sentences while protecting decimals like 99.95 or v1.2
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", stripped_block)
        protected = re.sub(
            r"\b(e\.g|i\.e|vs|etc|Dr|Mr|Ms|Prof|Inc|Ltd|U\.S)\.",
            lambda m: m.group(0).replace(".", "<DOT>"),
            protected,
            flags=re.IGNORECASE,
        )
        protected = _POST_PUNCT_CITATION_RE.sub(
            lambda m: f" {m.group(2).strip()}{m.group(1)} ",
            protected,
        ).strip()
        parts = _SENTENCE_SPLIT_RE.split(protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                raw_fragments.append(restored)

    merged_fragments: list[str] = []
    for fragment in raw_fragments:
        # Attach trailing citation-only fragments (e.g. "Claim text. [1]")
        if merged_fragments and _is_citation_only_fragment(fragment):
            merged_fragments[-1] = f"{merged_fragments[-1]} {fragment}".strip()
        else:
            merged_fragments.append(fragment)

    claims: list[ExtractedClaim] = []
    for idx, fragment in enumerate(merged_fragments, start=1):
        citations = parse_citations(fragment)
        clean_text = strip_citations(fragment)
        if not clean_text and not citations:
            continue
        claims.append(
            ExtractedClaim(
                index=idx,
                raw_text=fragment,
                clean_text=clean_text,
                citations=citations,
            )
        )
    return tuple(claims)


def _coerce_source_document(
    default_id: str, item: Any
) -> SourceDocument:
    if isinstance(item, str):
        return SourceDocument(doc_id=default_id, content=item)
    if not isinstance(item, dict):
        raise ValueError(f"Invalid source document entry for '{default_id}': {type(item)}")
    doc_id = str(item.get("doc_id") or item.get("id") or default_id)
    content = str(
        item.get("content")
        or item.get("text")
        or item.get("body")
        or item.get("snippet")
        or ""
    )
    title = str(item.get("title") or "")
    url = str(item.get("url") or item.get("uri") or "")
    known_keys = {"doc_id", "id", "content", "text", "body", "snippet", "title", "url", "uri"}
    metadata = {k: v for k, v in item.items() if k not in known_keys}
    if isinstance(item.get("metadata"), dict):
        metadata.update(item["metadata"])
    return SourceDocument(
        doc_id=doc_id,
        content=content,
        title=title,
        url=url,
        metadata=metadata,
    )


def parse_sources_data(data: Any) -> dict[str, SourceDocument]:
    """Normalize a corpus or per-case sources payload into a dict keyed by doc_id."""
    if data is None:
        return {}
    sources: dict[str, SourceDocument] = {}
    if isinstance(data, dict):
        if "documents" in data and isinstance(data["documents"], (list, dict)):
            return parse_sources_data(data["documents"])
        for key, value in data.items():
            doc = _coerce_source_document(str(key), value)
            sources[doc.doc_id] = doc
        return sources
    if isinstance(data, list):
        for idx, item in enumerate(data, start=1):
            doc = _coerce_source_document(str(idx), item)
            sources[doc.doc_id] = doc
        return sources
    raise ValueError(f"Unsupported corpus format: {type(data)}")


def load_corpus(path: str | Path) -> dict[str, SourceDocument]:
    """Load a shared grounding corpus from a JSON or JSONL file."""
    corpus_path = Path(path)
    text = corpus_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if corpus_path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
        return parse_sources_data(items)
    data = json.loads(text)
    return parse_sources_data(data)


def load_eval_cases(
    path: str | Path, shared_corpus: dict[str, SourceDocument] | None = None
) -> tuple[EvalCase, ...]:
    """Load evaluation cases from a JSONL or JSON file."""
    cases_path = Path(path)
    text = cases_path.read_text(encoding="utf-8").strip()
    if not text:
        return ()

    if cases_path.suffix.lower() == ".jsonl":
        raw_cases = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        loaded = json.loads(text)
        if isinstance(loaded, dict) and isinstance(loaded.get("cases"), list):
            raw_cases = loaded["cases"]
        elif isinstance(loaded, list):
            raw_cases = loaded
        else:
            raise ValueError("JSON eval cases must be a list or an object with a 'cases' list.")

    base_corpus = dict(shared_corpus or {})
    cases: list[EvalCase] = []
    for idx, entry in enumerate(raw_cases, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Eval case #{idx} must be a JSON object.")
        case_id = str(entry.get("case_id") or entry.get("id") or f"case-{idx}")
        question = str(entry.get("question") or entry.get("prompt") or entry.get("query") or "")
        answer = str(entry.get("answer") or entry.get("response") or entry.get("output") or "")
        raw_sources = entry.get("sources") or entry.get("contexts") or entry.get("documents")
        merged_sources = dict(base_corpus)
        if raw_sources is not None:
            merged_sources.update(parse_sources_data(raw_sources))
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        cases.append(
            EvalCase(
                case_id=case_id,
                question=question,
                answer=answer,
                sources=merged_sources,
                metadata=metadata,
            )
        )
    return tuple(cases)

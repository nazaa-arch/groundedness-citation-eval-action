# Groundedness & Citation Eval Action

[![CI](https://github.com/nazaa-arch/groundedness-citation-eval-action/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/groundedness-citation-eval-action/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

**Evaluation-as-CI/CD** for Retrieval-Augmented Generation (RAG) and AI agent outputs. Automatically verify claim groundedness, inline citation traceability (`[1]`, `[doc:id]`), orphan citations, and source contradictions before merging prompts, retrieval changes, or model updates.

- **Zero external runtime dependencies** — pure Python 3.10+ standard library (`re`, `json`, `argparse`, `pathlib`, `dataclasses`, `sys`).
- **Deterministic & fast** — runs offline in milliseconds inside any CI runner without paid LLM-as-a-judge calls.
- **CI/CD ready** — ships as a composite GitHub Action (`action.yml`), CLI (`groundedness-eval` / `python -m groundedness_eval`), and outputs JSON, Markdown PR/Step Summaries, and SARIF 2.1.0 reports.

---

## Why Evaluation-as-CI/CD?

RAG pipelines and agents silently regress when chunking, retrieval top-k, system prompts, or model versions change:
- **Hallucinated / ungrounded claims**: sentences that drift away from retrieved context.
- **Orphan citations**: inline markers like `[4]` or `[doc:missing]` pointing to nonexistent documents.
- **Numeric & polarity contradictions**: flipping `15 minutes` to `30 minutes`, or `never shared` to `shared`.

By gating pull requests on deterministic groundedness and citation metrics, regressions fail the build before reaching production.

---

## Evaluation Metrics

For every answer in your evaluation dataset, `groundedness_eval` extracts individual factual claims and inline citations (`[1]`, `[1, 2]`, `[doc:id]`), resolves them against per-case contexts or a shared corpus, and computes:

| Metric | Definition |
| --- | --- |
| **Token Overlap** | Recall of non-stopword claim tokens found in the cited source document(s). |
| **Bigram Overlap** | Recall of adjacent token pairs (2-grams) found in the cited source(s), rewarding phrase fidelity. |
| **Numeric Consistency** | Fraction of numbers, percentages, and currency figures in the claim verified in the cited source(s). |
| **Claim Groundedness Score** | Weighted blend: `0.45 * token + 0.25 * bigram + 0.30 * numeric` (when numbers are present) or `0.65 * token + 0.35 * bigram` (without numbers). Capped at `0.25` if a contradiction is flagged. |
| **Citation Precision** | Fraction of inline citation references that resolve to a real source **and** actively support the claim. |
| **Claim Citation Coverage** | Fraction of extracted claims backed by at least one valid, non-orphan citation. |
| **Orphan Citations** | Count of inline citations (`[99]`, `[doc:unknown]`) that do not exist in the corpus or case contexts. |
| **Contradictions** | Count of claims with numeric mismatches (same unit/context, conflicting value) or polarity/antonym inversions against their cited source. |

---

## GitHub Action Setup

Add the composite action to your workflow (see [`.github/workflows/groundedness-gate.yml`](.github/workflows/groundedness-gate.yml)):

```yaml
name: Groundedness & Citation Gate

on:
  pull_request:

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Run Groundedness & Citation Gate
        uses: ./ # Or owner/groundedness-citation-eval-action@v0.1.0
        with:
          cases: examples/eval_cases.jsonl
          corpus: examples/corpus.json
          min-groundedness: "0.70"
          min-citation-precision: "0.80"
          min-claim-coverage: "0.75"
          max-orphan-citations: "0"
          max-contradictions: "0"
          output-json: reports/groundedness-report.json
          output-markdown: reports/groundedness-report.md
          output-sarif: reports/groundedness-report.sarif.json
          github-step-summary: "true"
```

### Action Outputs

- `gate-passed` (`true` / `false`)
- `mean-groundedness`
- `citation-precision`
- `claim-citation-coverage`
- `orphan-citations`
- `contradictions`

---

## CLI Usage

Run directly from source with zero installation:

```bash
python -m groundedness_eval \
  --cases examples/eval_cases.jsonl \
  --corpus examples/corpus.json
```

Or install in editable/local mode to expose the `groundedness-eval` entry point:

```bash
pip install --no-build-isolation -e .
groundedness-eval --cases examples/eval_cases.jsonl --corpus examples/corpus.json
```

### Input Formats

- **Shared Corpus (`--corpus`)**: JSON (`{"documents": [...]}` or `{"1": "..."}` or `[...]`) or JSONL where each entry has `doc_id` (or `id`), `content` (or `text`), and optional `title` and `url`.
- **Eval Cases (`--cases`)**: JSONL or JSON containing `case_id`, `question`, `answer`, and optional per-case `sources` / `contexts` (which override or extend `--corpus`).

### Threshold Gating & Report Formats

```bash
# Strict release gate with JSON, Markdown, and SARIF outputs
python -m groundedness_eval \
  --cases examples/eval_cases.jsonl \
  --corpus examples/corpus.json \
  --min-groundedness 0.75 \
  --min-citation-precision 0.90 \
  --min-claim-coverage 0.85 \
  --max-orphan-citations 0 \
  --max-contradictions 0 \
  --format markdown \
  --output-json reports/report.json \
  --output-sarif reports/report.sarif.json
```

**Exit codes**:
- `0` — All gate thresholds passed (or `--no-fail-on-gate` was specified).
- `1` — One or more gate thresholds failed.
- `2` — Invalid input file or malformed dataset.

---

## Development & Tests

Run the full standard-library test suite:

```bash
python -m unittest discover -s tests -v
```

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).

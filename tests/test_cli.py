"""Unit tests for groundedness_eval.cli."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from groundedness_eval.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def test_cli_passes_on_example_dataset_and_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_out = tmp_path / "report.json"
            md_out = tmp_path / "report.md"
            sarif_out = tmp_path / "report.sarif.json"
            step_summary = tmp_path / "step_summary.md"
            github_output = tmp_path / "github_output.txt"

            env_patch = {
                "GITHUB_STEP_SUMMARY": str(step_summary),
                "GITHUB_OUTPUT": str(github_output),
            }
            stdout = StringIO()
            with patch.dict(os.environ, env_patch), redirect_stdout(stdout):
                exit_code = main(
                    [
                        "--cases",
                        str(REPO_ROOT / "examples" / "eval_cases.jsonl"),
                        "--corpus",
                        str(REPO_ROOT / "examples" / "corpus.json"),
                        "--output-json",
                        str(json_out),
                        "--output-markdown",
                        str(md_out),
                        "--output-sarif",
                        str(sarif_out),
                        "--github-step-summary",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn("PASSED", stdout.getvalue())
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())
            self.assertTrue(sarif_out.exists())
            self.assertTrue(step_summary.exists())
            self.assertIn("gate_passed=true", github_output.read_text(encoding="utf-8"))

    def test_cli_returns_exit_1_when_gate_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cases_file = tmp_path / "bad_cases.jsonl"
            cases_file.write_text(
                json.dumps(
                    {
                        "case_id": "fail-case",
                        "question": "What is the price?",
                        "answer": "It costs $999 [99].",
                        "sources": [{"doc_id": "1", "content": "It costs $19."}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            stdout = StringIO()
            with redirect_stdout(stdout):
                exit_code = main(["--cases", str(cases_file), "--format", "json"])

            self.assertEqual(exit_code, 1)
            payload = json.loads(stdout.getvalue())
            self.assertFalse(payload["gate"]["passed"])

    def test_cli_returns_exit_2_for_missing_file(self) -> None:
        exit_code = main(["--cases", "nonexistent_cases.jsonl"])
        self.assertEqual(exit_code, 2)


if __name__ == "__main__":
    unittest.main()

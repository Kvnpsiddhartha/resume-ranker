"""Regression tests for retrying malformed oracle labels on resume."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from precompute.step3_llm_score import _load_scored_ids


class LLMScoreRetryTests(unittest.TestCase):
    def test_parse_errors_are_not_treated_as_completed_labels(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "llm_scores.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps({"candidate_id": "bad", "parse_error": True}),
                        json.dumps({"candidate_id": "good", "parse_error": False}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_scored_ids(path), {"good"})


if __name__ == "__main__":
    unittest.main()

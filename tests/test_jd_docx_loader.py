"""Tests for semantic DOCX-to-Markdown JD loading."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from precompute.step1_parse_jd import load_jd_text


class JDDocumentLoaderTests(unittest.TestCase):
    def test_docx_semantics_are_converted_to_markdown_without_writing_a_copy(self):
        conversion_result = SimpleNamespace(
            value="<h1>Requirements</h1><ul><li><strong>Python</strong></li></ul>",
            messages=[],
        )
        mammoth = SimpleNamespace(convert_to_html=lambda _source: conversion_result)
        markdownify = SimpleNamespace(
            markdownify=lambda _html, **_kwargs: "# Requirements\n\n- **Python**\n"
        )
        with TemporaryDirectory() as directory:
            source = Path(directory) / "jd.docx"
            source.write_bytes(b"not inspected by the mocked converter")
            with patch.dict(sys.modules, {"mammoth": mammoth, "markdownify": markdownify}):
                markdown = load_jd_text(source)

            self.assertEqual(markdown, "# Requirements\n\n- **Python**")
            self.assertEqual(list(Path(directory).iterdir()), [source])


if __name__ == "__main__":
    unittest.main()

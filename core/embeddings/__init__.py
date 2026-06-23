"""Faceted profile text construction and normalized embedding utilities."""

from .embedder import EmbeddingEngine
from .text_builder import batch_build_texts, build_identity_text, build_skills_text, build_work_text

__all__ = [
    "EmbeddingEngine",
    "batch_build_texts",
    "build_identity_text",
    "build_skills_text",
    "build_work_text",
]

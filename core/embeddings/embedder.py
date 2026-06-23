"""A CPU-only, float32 sentence-transformer embedding wrapper."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from loguru import logger


class EmbeddingEngine:
    """Create reproducible, optionally L2-normalized sentence embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu", batch_size: int = 256,
                 show_progress: bool = True) -> None:
        if device != "cpu":
            raise ValueError("EmbeddingEngine is CPU-only for the ranking pipeline; use device='cpu'.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model_name, self.device, self.batch_size, self.show_progress = model_name, device, batch_size, show_progress
        self.model = self.load_model()

    def load_model(self) -> Any:
        """Load the configured model and provide an actionable offline-cache error."""
        try:
            from sentence_transformers import SentenceTransformer
            started = time.monotonic()
            model = SentenceTransformer(self.model_name, device=self.device)
            logger.info("Embedding model loaded", model=self.model_name, device=self.device,
                        elapsed_seconds=round(time.monotonic() - started, 2))
            return model
        except OSError as exc:
            raise RuntimeError(
                f"Unable to load embedding model {self.model_name!r}. Pre-download it with: "
                f"python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{self.model_name}')\""
            ) from exc

    @property
    def embedding_dim(self) -> int:
        dimension = self.model.get_sentence_embedding_dimension()
        if not isinstance(dimension, int) or dimension < 1:
            raise RuntimeError(f"Model {self.model_name!r} returned invalid embedding dimension: {dimension!r}")
        return dimension

    def encode_batch(self, texts: list[str], normalize: bool = True, desc: str = "Embedding") -> np.ndarray:
        """Encode text in batches, keeping empty inputs as explicit zero vectors."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")
        result = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        non_empty_indices: list[int] = []
        non_empty_texts: list[str] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"texts[{index}] must be str, got {type(text).__name__}")
            if text.strip():
                non_empty_indices.append(index)
                non_empty_texts.append(text)
        if not non_empty_texts:
            logger.warning("No non-empty texts supplied; returning zero embedding vectors", desc=desc, count=len(texts))
            return result
        if len(non_empty_texts) != len(texts):
            logger.warning("Empty texts encoded as zero vectors", desc=desc,
                           empty_count=len(texts) - len(non_empty_texts))
        encoded = self.model.encode(non_empty_texts, batch_size=self.batch_size,
                                    show_progress_bar=self.show_progress, convert_to_numpy=True,
                                    normalize_embeddings=normalize)
        encoded = np.asarray(encoded, dtype=np.float32)
        expected = (len(non_empty_texts), self.embedding_dim)
        if encoded.shape != expected:
            raise RuntimeError(f"Unexpected embedding shape {encoded.shape}; expected {expected}")
        result[non_empty_indices] = encoded
        if not np.isfinite(result).all():
            raise RuntimeError("Embedding model returned NaN or infinite values")
        return result

    def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """Return one float32 vector with shape ``(embedding_dim,)``."""
        return self.encode_batch([text], normalize=normalize, desc="Embedding single text")[0]

    def verify_normalization(self, matrix: np.ndarray, tolerance: float = 1e-5) -> bool:
        """Validate finite unit vectors, allowing deliberate zero vectors for empty input."""
        values = np.asarray(matrix)
        if values.ndim != 2 or values.shape[1] != self.embedding_dim or tolerance < 0:
            return False
        if not np.isfinite(values).all():
            return False
        norms = np.linalg.norm(values, axis=1)
        non_zero = norms > tolerance
        return bool(np.all(np.abs(norms[non_zero] - 1.0) <= tolerance))

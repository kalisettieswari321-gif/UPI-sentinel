"""Reusable Sentence Transformers embedding generation."""

from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384


class EmbeddingService(Protocol):
    """Minimal interface needed for embedding generation."""

    def encode(
        self,
        sentences: str | list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode strings into normalized vectors."""
        ...


class SentenceTransformerEmbeddings:
    """BGE small embedding wrapper with a reusable model instance."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(
        self,
        texts: str | list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Generate normalized vectors for one or multiple texts."""
        if isinstance(texts, str):
            if not texts.strip():
                raise ValueError("Text for embedding must not be empty.")
            return np.asarray(
                self.model.encode(
                    texts,
                    normalize_embeddings=normalize_embeddings,
                    show_progress_bar=show_progress_bar,
                ),
                dtype="float32",
            )

        if not texts:
            raise ValueError("Text list for embedding must not be empty.")
        if any(not text.strip() for text in texts):
            raise ValueError("Every text for embedding must be non-empty.")
        return np.asarray(
            self.model.encode(
                texts,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
            ),
            dtype="float32",
        )

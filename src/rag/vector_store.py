"""Local FAISS index creation, persistence, and loading."""

import json
import logging
from pathlib import Path

import faiss
import numpy as np

from src.rag.document_loader import LoadedDocument
from src.rag.embeddings import EmbeddingService

LOGGER = logging.getLogger(__name__)


class FaissVectorStore:
    """Store normalized chunk embeddings and source metadata with FAISS."""

    def __init__(
        self,
        index_directory: str | Path,
        embedding_service: EmbeddingService,
    ) -> None:
        self.directory = Path(index_directory)
        self.embedding_service = embedding_service
        self.index: faiss.Index | None = None
        self.metadata: list[dict[str, str]] = []
        self.texts: list[str] = []

    def build(self, chunks: list[LoadedDocument]) -> "FaissVectorStore":
        """Create a cosine-similarity FAISS index from document chunks."""
        if not chunks:
            raise ValueError("Cannot build a FAISS index from empty chunks.")

        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.encode(
            chunk_texts,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("Embedding output shape does not match the chunks.")

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        self.index = index
        self.texts = chunk_texts
        self.metadata = [dict(chunk.metadata) for chunk in chunks]
        LOGGER.info("Built FAISS index with %d chunks", len(chunks))
        return self

    def save(self) -> None:
        """Save the index, texts, and metadata into the index directory."""
        if self.index is None or not self.texts:
            raise ValueError("Cannot save an empty FAISS index.")

        self.directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.directory / "index.faiss"))
        (self.directory / "texts.json").write_text(
            json.dumps(self.texts, ensure_ascii=False),
            encoding="utf-8",
        )
        (self.directory / "metadata.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False),
            encoding="utf-8",
        )
        LOGGER.info("Saved FAISS index to local storage")

    def load(self) -> bool:
        """Load an existing index safely; return False if it is missing."""
        index_path = self.directory / "index.faiss"
        texts_path = self.directory / "texts.json"
        metadata_path = self.directory / "metadata.json"

        if not all(
            path.is_file()
            for path in (index_path, texts_path, metadata_path)
        ):
            LOGGER.info("No complete FAISS index found")
            return False

        try:
            self.index = faiss.read_index(str(index_path))
            self.texts = json.loads(texts_path.read_text(encoding="utf-8"))
            self.metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
            if not self.texts or len(self.texts) != len(self.metadata):
                raise ValueError("Stored FAISS metadata is incomplete.")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            LOGGER.warning("Could not load local FAISS index")
            self.index = None
            self.texts = []
            self.metadata = []
            return False

        LOGGER.info("Loaded FAISS index with %d chunks", len(self.texts))
        return True

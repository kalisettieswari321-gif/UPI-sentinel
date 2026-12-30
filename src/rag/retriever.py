"""Semantic retrieval from the local FAISS knowledge store."""

from dataclasses import dataclass

import numpy as np

from src.preprocessing import sanitize_text
from src.rag.embeddings import EmbeddingService
from src.rag.vector_store import FaissVectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """A relevant knowledge chunk with source attribution and score."""

    text: str
    source: str
    metadata: dict[str, str]
    similarity_score: float


class RagRetriever:
    """Retrieve top-K relevant evidence and discard weak matches."""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        embedding_service: EmbeddingService,
        top_k: int = 4,
        minimum_similarity: float = 0.35,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not 0.0 <= minimum_similarity <= 1.0:
            raise ValueError("minimum_similarity must be between 0 and 1.")
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.top_k = top_k
        self.minimum_similarity = minimum_similarity

    def retrieve(self, query: object) -> dict[str, object]:
        """Embed a question and return relevant chunks with source metadata."""
        if not isinstance(query, str):
            raise TypeError("RAG query must be a string.")
        cleaned_query = sanitize_text(query)
        if not cleaned_query:
            raise ValueError("RAG query must not be empty.")

        if self.vector_store.index is None:
            raise ValueError("FAISS index is missing or empty.")

        query_embedding = np.asarray(
            self.embedding_service.encode(
                cleaned_query,
                normalize_embeddings=True,
            ),
            dtype="float32",
        ).reshape(1, -1)
        if query_embedding.shape[1] != self.vector_store.index.d:
            raise ValueError("Query embedding dimension does not match the index.")

        requested_results = min(
            self.top_k,
            self.vector_store.index.ntotal,
        )
        scores, indices = self.vector_store.index.search(
            query_embedding,
            requested_results,
        )

        chunks: list[RetrievedChunk] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            similarity = float(score)
            if similarity < self.minimum_similarity:
                continue
            metadata = self.vector_store.metadata[index]
            chunks.append(
                RetrievedChunk(
                    text=self.vector_store.texts[index],
                    source=metadata.get("source", "unknown"),
                    metadata=metadata,
                    similarity_score=similarity,
                )
            )

        return {
            "query": cleaned_query,
            "chunks": chunks,
            "supporting_information": [chunk.text for chunk in chunks],
            "source_documents": list(
                dict.fromkeys(chunk.source for chunk in chunks)
            ),
        }

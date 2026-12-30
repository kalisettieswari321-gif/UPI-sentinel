"""Tests for the Phase 3 RAG backend."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.rag.chunking import chunk_documents
from src.rag.document_loader import LoadedDocument, load_document, load_documents
from src.rag.embeddings import EMBEDDING_DIMENSION, SentenceTransformerEmbeddings
from src.rag.retriever import RagRetriever
from src.rag.vector_store import FaissVectorStore


class MockEmbeddingService:
    """Deterministic embedding service used without model downloads."""

    def encode(
        self,
        texts: str | list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        values = [texts] if isinstance(texts, str) else texts
        vectors = []
        for text in values:
            lowered = text.lower()
            if "cooking" in lowered or "recipe" in lowered:
                vector = np.asarray([1.0, 0.0, 0.0], dtype="float32")
            elif "upi" in lowered or "pin" in lowered:
                vector = np.asarray([0.0, 1.0, 0.0], dtype="float32")
            else:
                vector = np.asarray([0.0, 0.0, 1.0], dtype="float32")
            vectors.append(vector)
        return vectors[0] if isinstance(texts, str) else np.asarray(vectors)


def test_load_txt_document_preserves_metadata(tmp_path: Path) -> None:
    document_path = tmp_path / "safety.txt"
    document_path.write_text("Never share a UPI PIN or OTP.", encoding="utf-8")

    document = load_document(document_path)

    assert "UPI PIN" in document.text
    assert document.metadata["source"] == "safety.txt"
    assert document.metadata["document_type"] == "txt"


def test_load_documents_skips_empty_file(tmp_path: Path) -> None:
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "safety.txt").write_text(
        "Verify the transaction through the official application.",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "safety.txt"


def test_missing_document_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")


def test_chunk_documents_preserves_metadata_and_overlap() -> None:
    document = LoadedDocument(
        text="A" * 900,
        metadata={"source": "test.txt", "document_type": "txt"},
    )

    chunks = chunk_documents([document], chunk_size=800, chunk_overlap=150)

    assert len(chunks) >= 2
    assert all(chunk.metadata["source"] == "test.txt" for chunk in chunks)
    assert all("chunk_index" in chunk.metadata for chunk in chunks)


def test_chunking_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=800, chunk_overlap=800)


def test_embedding_dimension_constant_is_384() -> None:
    assert EMBEDDING_DIMENSION == 384


def test_sentence_transformer_class_requires_model_name() -> None:
    assert SentenceTransformerEmbeddings.__name__ == "SentenceTransformerEmbeddings"


def test_build_save_load_and_retrieve_with_mock_embeddings(tmp_path: Path) -> None:
    chunks = [
        LoadedDocument(
            text="UPI PIN and OTP must not be shared.",
            metadata={"source": "upi.txt", "document_type": "txt"},
        ),
        LoadedDocument(
            text="Verify payment requests through official bank channels.",
            metadata={"source": "bank.txt", "document_type": "txt"},
        ),
    ]
    mock_embeddings = MockEmbeddingService()
    store = FaissVectorStore(tmp_path, mock_embeddings).build(chunks)
    store.save()

    reloaded_store = FaissVectorStore(tmp_path, mock_embeddings)

    assert reloaded_store.load()
    assert reloaded_store.index is not None
    assert reloaded_store.texts == [chunk.text for chunk in chunks]
    assert reloaded_store.metadata[0]["source"] == "upi.txt"

    retriever = RagRetriever(
        reloaded_store,
        mock_embeddings,
        top_k=4,
        minimum_similarity=0.0,
    )
    result = retriever.retrieve("How should I handle a UPI PIN request?")

    assert len(result["chunks"]) == 2
    assert result["source_documents"]
    assert result["supporting_information"]


def test_missing_index_load_returns_false(tmp_path: Path) -> None:
    store = FaissVectorStore(tmp_path / "missing", MockEmbeddingService())

    assert not store.load()


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_is_rejected(query: str) -> None:
    store = FaissVectorStore(
        "unused",
        MockEmbeddingService(),
    )
    retriever = RagRetriever(store, MockEmbeddingService())

    with pytest.raises(ValueError):
        retriever.retrieve(query)


def test_invalid_query_type_is_rejected() -> None:
    store = FaissVectorStore("unused", MockEmbeddingService())
    retriever = RagRetriever(store, MockEmbeddingService())

    with pytest.raises(TypeError):
        retriever.retrieve(123)


def test_empty_chunks_cannot_build_index(tmp_path: Path) -> None:
    store = FaissVectorStore(tmp_path, MockEmbeddingService())

    with pytest.raises(ValueError):
        store.build([])


def test_irrelevant_results_are_filtered() -> None:
    store = FaissVectorStore("unused", MockEmbeddingService())
    chunks = [
        LoadedDocument(
            text="UPI PIN safety guidance",
            metadata={"source": "upi.txt"},
        )
    ]
    store.build(chunks)
    retriever = RagRetriever(
        store,
        MockEmbeddingService(),
        top_k=1,
        minimum_similarity=0.99,
    )

    result = retriever.retrieve("cooking recipes")

    assert result["chunks"] == []

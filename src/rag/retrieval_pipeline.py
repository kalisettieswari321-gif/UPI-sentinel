"""Reusable orchestration for building and querying the RAG knowledge base."""

from pathlib import Path

from src.rag.chunking import chunk_documents
from src.rag.document_loader import load_documents
from src.rag.embeddings import (
    EMBEDDING_MODEL_NAME,
    SentenceTransformerEmbeddings,
)
from src.rag.retriever import RagRetriever
from src.rag.vector_store import FaissVectorStore


class RagPipeline:
    """Load, chunk, embed, index, and retrieve local fraud-prevention evidence."""

    def __init__(
        self,
        knowledge_directory: str | Path = "data/knowledge_base",
        index_directory: str | Path = "data/processed/faiss_index",
        top_k: int = 4,
        minimum_similarity: float = 0.35,
    ) -> None:
        self.knowledge_directory = Path(knowledge_directory)
        self.index_directory = Path(index_directory)
        self.embedding_service = SentenceTransformerEmbeddings(
            EMBEDDING_MODEL_NAME
        )
        self.vector_store = FaissVectorStore(
            self.index_directory,
            self.embedding_service,
        )
        self.retriever = RagRetriever(
            self.vector_store,
            self.embedding_service,
            top_k=top_k,
            minimum_similarity=minimum_similarity,
        )

    def build_index(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> int:
        """Build and save a fresh index, returning the generated chunk count."""
        documents = load_documents(self.knowledge_directory)
        if not documents:
            raise ValueError("Knowledge base contains no readable documents.")
        chunks = chunk_documents(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError("Knowledge base produced no usable chunks.")
        self.vector_store.build(chunks).save()
        return len(chunks)

    def load_index(self) -> bool:
        """Load an existing index, returning whether loading succeeded."""
        return self.vector_store.load()

    def retrieve(self, question: object) -> dict[str, object]:
        """Retrieve evidence for a question when a complete index is available."""
        if self.vector_store.index is None:
            if not self.load_index():
                raise ValueError(
                    "No usable FAISS index is available. Build it first."
                )
        return self.retriever.retrieve(question)

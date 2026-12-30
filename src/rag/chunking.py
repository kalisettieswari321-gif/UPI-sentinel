"""Chunk documents while preserving source metadata."""

from dataclasses import replace

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.document_loader import LoadedDocument


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[LoadedDocument]:
    """Split documents and copy source metadata to every resulting chunk."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[LoadedDocument] = []

    for document in documents:
        split_texts = splitter.split_text(document.text)
        for chunk_index, chunk_text in enumerate(split_texts):
            chunk_metadata = dict(document.metadata)
            chunk_metadata["chunk_index"] = str(chunk_index)
            chunks.append(
                replace(
                    document,
                    text=chunk_text.strip(),
                    metadata=chunk_metadata,
                )
            )
    return [chunk for chunk in chunks if chunk.text]

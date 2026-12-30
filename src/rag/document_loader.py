"""Load TXT and PDF documents from the local knowledge base."""

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src.logging_config import configure_logging

configure_logging()
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedDocument:
    """One loaded document with text and source metadata."""

    text: str
    metadata: dict[str, str]


def load_document(file_path: str | Path) -> LoadedDocument:
    """Load one PDF or TXT file and preserve its source metadata."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Knowledge document not found: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            reader = PdfReader(str(path))
            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )
        else:
            raise ValueError(
                f"Unsupported knowledge document format: {suffix or 'none'}"
            )
    except (OSError, UnicodeDecodeError) as exc:
        LOGGER.warning("Could not read knowledge document: %s", path.name)
        raise ValueError(f"Could not read knowledge document: {path.name}") from exc

    cleaned_text = "\n".join(
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ).strip()
    if not cleaned_text:
        raise ValueError(f"Knowledge document is empty or unreadable: {path.name}")

    metadata = {
        "source": path.name,
        "source_path": str(path),
        "document_type": suffix.lstrip("."),
    }
    LOGGER.info("Loaded knowledge document: %s", path.name)
    return LoadedDocument(text=cleaned_text, metadata=metadata)


def load_documents(directory: str | Path) -> list[LoadedDocument]:
    """Load supported documents from a directory without recursing."""
    directory_path = Path(directory)
    if not directory_path.is_dir():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {directory_path}"
        )

    documents: list[LoadedDocument] = []
    for path in sorted(directory_path.iterdir()):
        if path.is_file() and path.suffix.lower() in {".txt", ".pdf"}:
            try:
                documents.append(load_document(path))
            except ValueError as exc:
                LOGGER.warning("%s", exc)
    return documents

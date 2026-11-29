"""Read a folder of PDF, text, markdown, and CSV documents."""

from __future__ import annotations

import csv
from pathlib import Path

from forgeai.errors import EmptyDocumentsError, MissingDocumentsError
from forgeai.schemas import DocumentInventoryItem, LoadedDocument

READABLE = {".pdf", ".txt", ".md", ".csv"}
EXCERPT_CHARS = 400


def load_documents(folder: Path) -> list[LoadedDocument]:
    """Load every readable file. Empty and missing folders are errors, not empty agents."""
    path = Path(folder)
    if not path.exists() or not path.is_dir():
        raise MissingDocumentsError(f"Document folder does not exist: {path}")
    files = sorted(
        item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in READABLE
    )
    if not files:
        raise EmptyDocumentsError(
            f"No PDF, TXT, MD, or CSV files were found in {path}."
        )
    documents: list[LoadedDocument] = []
    for file_path in files:
        text = _read_file(file_path)
        if not text.strip():
            continue
        documents.append(
            LoadedDocument(
                source=file_path.name,
                kind=file_path.suffix.lower().lstrip("."),
                text=text.strip(),
            )
        )
    if not documents:
        raise EmptyDocumentsError(f"Files in {path} were readable but contained no text.")
    return documents


def inventory(documents: list[LoadedDocument]) -> list[DocumentInventoryItem]:
    return [
        DocumentInventoryItem(
            source=doc.source,
            kind=doc.kind,
            chars=len(doc.text),
            excerpt=doc.text[:EXCERPT_CHARS],
        )
        for doc in documents
    ]


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            return _read_pdf(path)
        if suffix == ".csv":
            return _read_csv(path)
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise MissingDocumentsError(f"Could not read {path.name}: {exc}") from exc


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise MissingDocumentsError("pypdf is not installed. Run: pip install -r requirements.txt") from exc
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise MissingDocumentsError(f"Could not open PDF {path.name}: {exc}") from exc
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def _read_csv(path: Path) -> str:
    """Render each row as 'column: value' so later fact checks can quote a cell."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise MissingDocumentsError(f"Could not read {path.name}: {exc}") from exc
    rows = list(csv.reader(raw.splitlines()))
    if not rows:
        return ""
    header = rows[0]
    lines = [", ".join(header)]
    for row in rows[1:]:
        if not any(cell.strip() for cell in row):
            continue
        pairs = []
        for index, cell in enumerate(row):
            column = header[index] if index < len(header) else f"column_{index + 1}"
            pairs.append(f"{column}: {cell}")
        lines.append("; ".join(pairs))
    return "\n".join(lines)

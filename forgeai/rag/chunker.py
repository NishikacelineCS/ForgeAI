"""Split document text into overlapping chunks."""

from __future__ import annotations


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Character chunks. Overlap is clamped so the window always moves forward."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    size = max(200, chunk_size)
    step = max(1, size - max(0, min(overlap, size - 1)))
    chunks = []
    start = 0
    while start < len(cleaned):
        piece = cleaned[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(cleaned):
            break
        start += step
    return chunks

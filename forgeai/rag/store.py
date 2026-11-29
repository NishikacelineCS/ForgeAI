"""Chroma collection for one agent. The chat runner reloads the same path."""

from __future__ import annotations

from pathlib import Path

import chromadb

from forgeai.rag.chunker import chunk_text
from forgeai.schemas import LoadedDocument, RetrievedChunk


class VectorStore:
    def __init__(self, path: Path, collection_name: str, embedding) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding = embedding
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding,
        )

    def replace_documents(self, documents: list[LoadedDocument], chunk_size: int, overlap: int) -> int:
        existing = self.collection.get(include=[])
        if existing.get("ids"):
            self.collection.delete(ids=existing["ids"])
        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict] = []
        for document in documents:
            for index, piece in enumerate(chunk_text(document.text, chunk_size, overlap)):
                chunk_id = f"{document.source}::{index}"
                ids.append(chunk_id)
                texts.append(piece)
                metadatas.append({"source": document.source, "chunk_id": chunk_id})
        if not ids:
            return 0
        self.collection.add(ids=ids, documents=texts, metadatas=metadatas)
        return len(ids)

    def query(self, text: str, top_k: int) -> list[RetrievedChunk]:
        count = self.collection.count()
        if count == 0:
            return []
        result = self.collection.query(
            query_texts=[text],
            n_results=min(top_k, count),
            include=["documents", "metadatas"],
        )
        chunks: list[RetrievedChunk] = []
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]
        for index, document in enumerate(documents):
            meta = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
            chunks.append(
                RetrievedChunk(
                    source=str(meta.get("source", "unknown")),
                    text=document or "",
                    chunk_id=str(meta.get("chunk_id") or (ids[index] if index < len(ids) else index)),
                )
            )
        return chunks

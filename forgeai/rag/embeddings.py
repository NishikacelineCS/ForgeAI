"""Embedding functions. Tests use the offline hash backend."""

from __future__ import annotations

import hashlib
import math
import re

from forgeai.errors import ForgeAIError


class HashEmbedding:
    """Bag-of-words hashing. Deterministic and offline. Not used for the real demos."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def name(self) -> str:
        return "hash"

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in input]

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_query(self, input):
        if isinstance(input, str):
            return self._embed(input)
        embedded = self.__call__(list(input))
        return embedded[0] if len(embedded) == 1 else embedded

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
        if not tokens:
            tokens = ["empty"]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def build_embedding(backend: str):
    if backend == "hash":
        return HashEmbedding()
    if backend == "minilm":
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        except ImportError as exc:
            raise ForgeAIError(
                "ChromaDB is not installed, so the MiniLM embedding backend is unavailable."
            ) from exc
        return DefaultEmbeddingFunction()
    raise ForgeAIError(
        f"Unknown EMBEDDING_BACKEND {backend!r}. Use 'minilm' or 'hash'."
    )

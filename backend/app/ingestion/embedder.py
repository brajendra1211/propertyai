"""Embedding providers.

`local` uses BAAI/bge-m3 (multilingual, 1024-dim) so a Hindi question can match
English statute text. `fake` is a deterministic hash embedding for tests only.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.core.config import get_settings


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LocalEmbedder:
    def __init__(self, model_name: str, dim: int):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = dim
        self._cache: dict[str, np.ndarray] = {}
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        actual = get_dim()
        if actual != dim:
            raise ValueError(f"{model_name} produces {actual}-dim vectors but EMBEDDING_DIM={dim}")

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return list(self.model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> list[np.ndarray]:
        """One batched forward pass for all queries; recent queries come from a small cache."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for t, v in zip(missing, self.model.encode(missing, normalize_embeddings=True, batch_size=16)):
                self._cache[t] = v
            while len(self._cache) > 2000:
                self._cache.pop(next(iter(self._cache)))
        return [self._cache[t] for t in texts]


class FakeEmbedder:
    """Bag-of-words hashing. Not semantic; only for tests and offline wiring checks."""

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_queries(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vec(t) for t in texts]


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    if s.embedding_provider == "local":
        return LocalEmbedder(s.embedding_model, s.embedding_dim)
    if s.embedding_provider == "fake":
        return FakeEmbedder(s.embedding_dim)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER {s.embedding_provider!r}")

"""Embedders.

``HashedNgramEmbedder`` is stateless, offline and language-agnostic: it hashes character n-grams of
each word into a fixed-size vector. Character n-grams help with Georgian, which is highly
agglutinative (one word has many surface forms), where whole-word matching misses a lot.
It cannot match *across* languages. For that, plug in a multilingual model (see
``SentenceTransformerEmbedder``); the rest of the pipeline does not change.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


class HashedNgramEmbedder:
    def __init__(self, dim: int = 1024, ngrams: tuple[int, ...] = (3, 4, 5)):
        self.dim, self.ngrams = dim, ngrams

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"\w+", normalize(text)):
            padded = f"#{tok}#"
            for n in self.ngrams:
                for i in range(len(padded) - n + 1):
                    gram = padded[i:i + n]
                    h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=4).digest(), "big")
                    vec[h % self.dim] += float(n)          # longer grams are more specific
        np.sqrt(vec, out=vec)                              # sub-linear term frequency
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class SentenceTransformerEmbedder:
    """Optional multilingual embedder (e.g. 'intfloat/multilingual-e5-small').

    Needs `pip install sentence-transformers`. NOT exercised by the offline tests.
    """

    def __init__(self, model: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class OllamaEmbedder:
    """Multilingual embeddings through Ollama's /api/embed (default: bge-m3, 1024 dims, strong on Georgian
    and cross-lingual retrieval). Works against a local server or Ollama cloud.

    Covered by offline tests with a fake server; NOT yet measured against a real bge-m3 here.
    """

    def __init__(self, model: str = "bge-m3", host: str | None = None, api_key: str | None = None,
                 transport=None, batch: int = 16, dim: int = 1024):
        import os

        self.model = model
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY")
        self.transport, self.batch, self.dim = transport, batch, dim

    def embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        if not texts:
            return np.zeros((0, self.dim), np.float32)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        rows: list[list[float]] = []
        with httpx.Client(timeout=120, transport=self.transport) as client:
            for i in range(0, len(texts), self.batch):
                for attempt in range(3):                       # transient failures: retry with backoff
                    r = client.post(f"{self.host}/api/embed", headers=headers,
                                    json={"model": self.model, "input": texts[i:i + self.batch]})
                    if r.status_code < 500 and r.status_code != 429:
                        break
                    import time
                    time.sleep(0.4 * 2 ** attempt)
                r.raise_for_status()
                rows += r.json()["embeddings"]
        mat = np.asarray(rows, dtype=np.float32)
        self.dim = mat.shape[1]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.where(norms == 0, 1, norms)


def make_embedder(spec: str | None = None):
    """'hashed' (default, offline) | 'ollama:<model>' | 'st:<sentence-transformers model>'."""
    spec = spec or "hashed"
    if spec == "hashed":
        return HashedNgramEmbedder()
    kind, _, name = spec.partition(":")
    if kind == "ollama":
        return OllamaEmbedder(name or "bge-m3")
    if kind == "st":
        return SentenceTransformerEmbedder(name or "intfloat/multilingual-e5-small")
    raise ValueError(f"unknown embedder spec {spec!r}")

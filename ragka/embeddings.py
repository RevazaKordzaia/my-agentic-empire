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

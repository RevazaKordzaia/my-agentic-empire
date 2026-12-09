"""BM25 keyword index with light stemming that suits Georgian (suffix-heavy) and English.

Why lexical search next to vectors: exact terms (names, numbers, codes like INV-2001, "NDA")
are where embeddings are weakest and BM25 is strongest; fusing both recovers what either misses.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunking import Chunk
from .embeddings import normalize

STOP = {
    "the", "a", "an", "of", "to", "is", "are", "can", "how", "what", "many", "much", "do", "does", "per", "in",
    "on", "for", "and", "or", "be", "must", "when", "i", "we", "my", "it", "that", "this", "with", "by",
    "რა", "არის", "თუ", "არა", "და", "რომ", "უნდა", "ან", "რამდენი", "როდის", "ვინ", "როგორ",
}


def stem(tok: str) -> str:
    if any("Ⴀ" <= ch <= "ჿ" for ch in tok):
        return tok[:5]                                  # Georgian: stable root is usually the first letters
    if len(tok) > 3 and tok.endswith("s"):
        tok = tok[:-1]
    return tok[:7]


def tokens(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"\w+", normalize(text)) if t not in STOP and len(t) > 1]


def visible(chunk: Chunk, groups: set[str] | None) -> bool:
    if groups is None or not chunk.acl or "admin" in groups:
        return True
    return bool(groups & set(chunk.acl))


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: dict[str, Chunk] = {}
        self._tf: dict[str, Counter] = {}
        self._dirty = True
        self._df: Counter = Counter()
        self._avg = 1.0

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            self.chunks[c.id] = c
            self._tf[c.id] = Counter(tokens(c.text + " " + c.heading))
        self._dirty = True

    def remove_doc(self, doc_id: str) -> None:
        for cid in [i for i, c in self.chunks.items() if c.doc_id == doc_id]:
            del self.chunks[cid], self._tf[cid]
        self._dirty = True

    def _refresh(self) -> None:
        if not self._dirty:
            return
        self._df = Counter(t for tf in self._tf.values() for t in tf)
        self._avg = (sum(sum(tf.values()) for tf in self._tf.values()) / len(self._tf)) if self._tf else 1.0
        self._dirty = False

    def _idf(self, term: str) -> float:
        n, df = len(self._tf), self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int, groups: set[str] | None = None) -> list[tuple[Chunk, float]]:
        """Returns (chunk, score in [0,1]); the score is normalised by the best score the query could reach."""
        self._refresh()
        q = list(dict.fromkeys(tokens(query)))
        if not q or not self._tf:
            return []
        ceiling = sum(self._idf(t) * (self.k1 + 1) for t in q) or 1.0
        out = []
        for cid, tf in self._tf.items():
            chunk = self.chunks[cid]
            if not visible(chunk, groups):
                continue
            length = sum(tf.values()) or 1
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self._idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self._avg))
            if s > 0:
                out.append((chunk, min(1.0, s / ceiling)))
        out.sort(key=lambda x: -x[1])
        return out[:k]

    def coverage(self, query: str, chunk: Chunk) -> float:
        """Fraction of distinct (non-stopword) query terms that occur in the chunk."""
        q = set(tokens(query))
        if not q:
            return 0.0
        have = self._tf.get(chunk.id) or Counter(tokens(chunk.text + " " + chunk.heading))
        return sum(1 for t in q if t in have) / len(q)

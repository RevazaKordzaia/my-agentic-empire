"""Vector stores. InMemoryStore is used offline/CI; PgVectorStore targets PostgreSQL + pgvector."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .chunking import Chunk


class Store(Protocol):
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...


class InMemoryStore:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])

    def search(self, vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        if self.matrix is None:
            return []
        scores = self.matrix @ vector                      # cosine: vectors are L2-normalised
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    heading TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    embedding vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
"""


class PgVectorStore:
    """PostgreSQL + pgvector. Needs `pip install psycopg[binary]` and a pgvector-enabled server
    (see docker-compose.yml). Integration test is skipped unless DATABASE_URL is set."""

    def __init__(self, dsn: str, dim: int):
        import psycopg  # type: ignore

        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute(SCHEMA_SQL.format(dim=dim))

    @staticmethod
    def _lit(vec: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.6f}" for x in vec.tolist()) + "]"

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            for c, v in zip(chunks, vectors):
                cur.execute(
                    "INSERT INTO chunks (id, doc_id, heading, text, embedding) VALUES (%s,%s,%s,%s,%s::vector) "
                    "ON CONFLICT (id) DO UPDATE SET text=EXCLUDED.text, embedding=EXCLUDED.embedding",
                    (c.id, c.doc_id, c.heading, c.text, self._lit(v)))

    def search(self, vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        rows = self.conn.execute(
            "SELECT id, doc_id, heading, text, 1 - (embedding <=> %s::vector) AS score "
            "FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
            (self._lit(vector), self._lit(vector), k)).fetchall()
        return [(Chunk(r[0], r[1], r[3], r[2]), float(r[4])) for r in rows]

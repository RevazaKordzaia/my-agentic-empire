"""Vector stores with per-chunk access control.

InMemoryStore is used offline/CI; PgVectorStore targets PostgreSQL + pgvector.
`groups=None` means "no filtering" (internal use). Otherwise a chunk is visible if it is public
(empty ACL), the caller is in `admin`, or the caller shares a group with the chunk's ACL.
The filter runs inside the search, so hidden text can never reach generation or citations.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .chunking import Chunk
from .lexical import visible


class Store(Protocol):
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int, groups: set[str] | None = None) -> list[tuple[Chunk, float]]: ...
    def vectors_for(self, ids: list[str]) -> dict[str, np.ndarray]: ...
    def delete_doc(self, doc_id: str) -> int: ...
    def all_chunks(self) -> list[Chunk]: ...


class InMemoryStore:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        self.delete_doc_ids({c.id for c in chunks})            # upsert semantics, like the Postgres store
        self.chunks.extend(chunks)
        self.matrix = vectors if self.matrix is None or not len(self.matrix) else np.vstack([self.matrix, vectors])

    def delete_doc_ids(self, ids: set[str]) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.id not in ids]
        if len(keep) != len(self.chunks):
            self.matrix = self.matrix[keep] if keep else None
            self.chunks = [self.chunks[i] for i in keep]

    def delete_doc(self, doc_id: str) -> int:
        ids = {c.id for c in self.chunks if c.doc_id == doc_id}
        self.delete_doc_ids(ids)
        return len(ids)

    def search(self, vector: np.ndarray, k: int = 5, groups: set[str] | None = None) -> list[tuple[Chunk, float]]:
        if self.matrix is None:
            return []
        scores = self.matrix @ vector                      # cosine: vectors are L2-normalised
        order = [i for i in np.argsort(-scores) if visible(self.chunks[i], groups)][:k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def vectors_for(self, ids: list[str]) -> dict[str, np.ndarray]:
        pos = {c.id: i for i, c in enumerate(self.chunks)}
        return {i: self.matrix[pos[i]] for i in ids if i in pos}

    def all_chunks(self) -> list[Chunk]:
        return list(self.chunks)


SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    heading TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    acl TEXT[] NOT NULL DEFAULT '{{}}',
    embedding vector({dim}) NOT NULL
);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS acl TEXT[] NOT NULL DEFAULT '{{}}';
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
                    "INSERT INTO chunks (id, doc_id, heading, text, acl, embedding) VALUES (%s,%s,%s,%s,%s,%s::vector) "
                    "ON CONFLICT (id) DO UPDATE SET text=EXCLUDED.text, heading=EXCLUDED.heading, "
                    "acl=EXCLUDED.acl, embedding=EXCLUDED.embedding",
                    (c.id, c.doc_id, c.heading, c.text, list(c.acl), self._lit(v)))

    def search(self, vector: np.ndarray, k: int = 5, groups: set[str] | None = None) -> list[tuple[Chunk, float]]:
        lit = self._lit(vector)
        base = ("SELECT id, doc_id, heading, text, acl, 1 - (embedding <=> %s::vector) AS score FROM chunks {where} "
                "ORDER BY embedding <=> %s::vector LIMIT %s")
        if groups is None or "admin" in groups:
            rows = self.conn.execute(base.format(where=""), (lit, lit, k)).fetchall()
        else:
            rows = self.conn.execute(
                base.format(where="WHERE cardinality(acl) = 0 OR acl && %s::text[]"),
                (lit, list(groups), lit, k)).fetchall()
        return [(Chunk(r[0], r[1], r[3], r[2], tuple(r[4])), float(r[5])) for r in rows]

    def vectors_for(self, ids: list[str]) -> dict[str, np.ndarray]:
        if not ids:
            return {}
        rows = self.conn.execute("SELECT id, embedding::text FROM chunks WHERE id = ANY(%s)", (ids,)).fetchall()
        return {r[0]: np.asarray([float(x) for x in r[1].strip("[]").split(",")], dtype=np.float32) for r in rows}

    def delete_doc(self, doc_id: str) -> int:
        return self.conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,)).rowcount

    def all_chunks(self) -> list[Chunk]:
        rows = self.conn.execute("SELECT id, doc_id, heading, text, acl FROM chunks ORDER BY id").fetchall()
        return [Chunk(r[0], r[1], r[3], r[2], tuple(r[4])) for r in rows]

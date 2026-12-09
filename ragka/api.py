"""FastAPI wrapper: POST /ask {question} -> answer + citations."""
from __future__ import annotations

import os
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .rag import AnthropicGenerator, OllamaGenerator, RAGService
from .store import PgVectorStore

DOCS = Path(os.getenv("DOCS_DIR", Path(__file__).parent / "sample_docs"))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


def _connect_with_retry(dsn: str, dim: int, attempts: int = 30, delay: float = 1.0):
    """Postgres may still be starting (docker-compose, CI): retry instead of crashing."""
    last: Exception | None = None
    for _ in range(attempts):
        try:
            return PgVectorStore(dsn, dim)
        except Exception as e:  # psycopg.OperationalError and friends
            last = e
            time.sleep(delay)
    raise RuntimeError(f"database not reachable after {attempts} attempts: {last}")


def build_service() -> RAGService:
    gen = None
    if os.getenv("ANTHROPIC_API_KEY"):
        gen = AnthropicGenerator()
    elif os.getenv("OLLAMA_MODEL") or os.getenv("OLLAMA_HOST"):
        gen = OllamaGenerator()
    svc = RAGService(generator=gen)
    if os.getenv("DATABASE_URL"):
        svc.store = _connect_with_retry(os.environ["DATABASE_URL"], svc.embedder.dim)
    svc.ingest_directory(DOCS)
    return svc


def create_app(service: RAGService | None = None) -> FastAPI:
    app = FastAPI(title="ragka: Georgian/English document Q&A", version="1.0.0")
    holder: dict[str, RAGService] = {}

    def svc() -> RAGService:
        # Built lazily so importing this module never touches the network/DB.
        if "s" not in holder:
            holder["s"] = service or build_service()
        return holder["s"]

    @app.on_event("startup")
    def _warm() -> None:
        svc()

    @app.get("/health")
    def health():
        return {"status": "ok", "store": type(svc().store).__name__}

    @app.post("/ask")
    def ask(req: AskRequest):
        return asdict(svc().answer(req.question))

    return app


app = create_app()

"""FastAPI wrapper: grounded Q&A with citations, document upload, per-user access control, memory, feedback."""
from __future__ import annotations

import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .embeddings import make_embedder
from .feedback import FeedbackLog
from .loaders import UnsupportedFile, doc_id_from_filename, extract_text
from .rag import AnthropicGenerator, OllamaGenerator, RAGService
from .store import PgVectorStore

DOCS = Path(__file__).parent / "sample_docs"


@dataclass(frozen=True)
class Principal:
    user: str
    groups: frozenset[str]

    @property
    def can_edit(self) -> bool:
        return bool(self.groups & {"admin", "editor"})


def parse_keys(raw: str) -> dict[str, Principal]:
    """RAGKA_KEYS="key:user:group1|group2,key2:user2:" (groups optional)."""
    out: dict[str, Principal] = {}
    for part in filter(None, (p.strip() for p in raw.split(","))):
        pieces = part.split(":")
        if len(pieces) < 2:
            raise ValueError(f"bad RAGKA_KEYS entry (want key:user:groups): {part!r}")
        groups = frozenset(g for g in (pieces[2].split("|") if len(pieces) > 2 else []) if g)
        out[pieces[0]] = Principal(pieces[1], groups)
    return out


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    session_id: str | None = Field(None, max_length=64)


class FeedbackRequest(BaseModel):
    answer_id: str
    helpful: bool
    comment: str = Field("", max_length=500)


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
    embedder = make_embedder(os.getenv("RAGKA_EMBEDDER"))
    store = _connect_with_retry(os.environ["DATABASE_URL"], embedder.dim) if os.getenv("DATABASE_URL") else None
    svc = RAGService(store=store, embedder=embedder, generator=gen)
    svc.ingest_directory(DOCS)
    return svc


def create_app(service: RAGService | None = None, keys: dict[str, Principal] | None = None,
               feedback_path: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        svc()                                   # build the service (ingest + DB connect) at startup, not at import
        yield

    app = FastAPI(title="ragka: Georgian/English document Q&A", version="2.0.0", lifespan=lifespan)
    keys = parse_keys(os.getenv("RAGKA_KEYS", "")) if keys is None else keys
    feedback = FeedbackLog(feedback_path or os.getenv("RAGKA_FEEDBACK"))
    holder: dict[str, RAGService] = {}
    recent: "OrderedDict[str, dict]" = OrderedDict()          # answer_id -> {user, question, answer}

    def svc() -> RAGService:
        # Built lazily so importing this module never touches the network/DB.
        if "s" not in holder:
            holder["s"] = service or build_service()
        return holder["s"]

    def who(x_api_key: str | None = Header(None)) -> Principal:
        if not keys:
            return Principal("anonymous", frozenset())           # open demo mode: public documents only
        p = keys.get(x_api_key or "")
        if p is None:
            raise HTTPException(401, "missing or invalid X-API-Key")
        return p

    def editor(p: Principal = Depends(who)) -> Principal:
        if keys and not p.can_edit:
            raise HTTPException(403, "uploading and deleting documents needs the 'editor' or 'admin' group")
        return p

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        s = svc()
        return {"status": "ok", "store": type(s.store).__name__, "embedder": type(s.embedder).__name__,
                "hybrid": s.hybrid, "auth": bool(keys)}

    @app.post("/ask")
    def ask(req: AskRequest, p: Principal = Depends(who)):
        s = svc()
        groups = set(p.groups)
        ans = s.answer(req.question, groups=groups, history=s.memory.get(p.user, req.session_id))
        s.memory.add(p.user, req.session_id, req.question, ans.text)
        recent[ans.id] = {"user": p.user, "question": req.question, "answer": ans.text}
        while len(recent) > 500:
            recent.popitem(last=False)
        return {**asdict(ans), "session_id": req.session_id}

    @app.get("/documents")
    def documents(p: Principal = Depends(who)):
        return svc().documents(set(p.groups))

    @app.post("/documents", status_code=201)
    async def upload(file: UploadFile = File(...), acl: str = Form(""), p: Principal = Depends(editor)):
        wanted = tuple(g.strip() for g in acl.split(",") if g.strip())
        if "admin" not in p.groups and not set(wanted) <= set(p.groups):
            raise HTTPException(403, "you can only restrict a document to groups you belong to")
        try:
            text = extract_text(file.filename or "upload.txt", await file.read())
        except UnsupportedFile as exc:
            raise HTTPException(415, str(exc))
        doc_id = doc_id_from_filename(file.filename or "upload")
        if any(d["doc_id"] == doc_id and d["acl"] for d in svc().documents(None)) and not set(p.groups) & {"admin"}:
            existing = next(d for d in svc().documents(None) if d["doc_id"] == doc_id)
            if not set(existing["acl"]) & set(p.groups):
                raise HTTPException(403, "a restricted document with this name already exists")
        n = svc().ingest_text(doc_id, text, acl=wanted)
        if n == 0:
            raise HTTPException(422, "no text could be extracted from this file")
        return {"doc_id": doc_id, "chunks": n, "acl": list(wanted)}

    @app.delete("/documents/{doc_id}")
    def delete(doc_id: str, p: Principal = Depends(editor)):
        visible_ids = {d["doc_id"] for d in svc().documents(set(p.groups))}
        if doc_id not in visible_ids:
            raise HTTPException(404, "document not found")
        return {"deleted_chunks": svc().delete_document(doc_id)}

    @app.post("/feedback")
    def give_feedback(req: FeedbackRequest, p: Principal = Depends(who)):
        rec = recent.get(req.answer_id)
        if rec is None or rec["user"] != p.user:
            raise HTTPException(404, "unknown answer id")
        feedback.add({"answer_id": req.answer_id, "helpful": req.helpful, "comment": req.comment,
                      "question": rec["question"], "answer": rec["answer"], "user": p.user})
        return {"ok": True}

    @app.get("/feedback/stats")
    def feedback_stats(_: Principal = Depends(editor)):
        return feedback.stats()

    return app


app = create_app()

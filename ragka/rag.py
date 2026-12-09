"""RAG service: ingest -> retrieve -> answer with citations, or abstain when evidence is weak."""
from __future__ import annotations

import os
import re
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunking import Chunk, chunk_document, load_directory, split_sentences
from .embeddings import Embedder, HashedNgramEmbedder
from .lexical import BM25
from .store import InMemoryStore, Store

NO_ANSWER = {"ka": "ამ კითხვაზე პასუხი დოკუმენტებში ვერ მოვძებნე.",
             "en": "I could not find the answer to that in the documents."}


def language_of(text: str) -> str:
    geo = sum(1 for ch in text if "Ⴀ" <= ch <= "ჿ")
    letters = sum(1 for ch in text if ch.isalpha()) or 1
    return "ka" if geo / letters > 0.4 else "en"


@dataclass
class Citation:
    n: int
    doc_id: str
    chunk_id: str
    score: float
    snippet: str


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    language: str
    citations: list[Citation] = field(default_factory=list)
    id: str = field(default_factory=lambda: "ans_" + uuid.uuid4().hex[:8])
    contextualized: bool = False        # the retrieval query was expanded with the previous question
    confidence: dict = field(default_factory=dict)   # cosine / bm25 / coverage of the top hit (for debugging)


@dataclass
class Hit:
    chunk: Chunk
    cosine: float
    bm25: float
    coverage: float
    score: float                        # final rerank score


class Generator(Protocol):
    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder,
                 history: list[tuple[str, str]] | None = None) -> str: ...


class ExtractiveGenerator:
    """Offline generator: returns the most question-relevant sentence(s) verbatim from the sources.
    Cannot hallucinate by construction, which makes it a good baseline to compare an LLM against."""

    uses_expanded_query = True        # no conversation awareness of its own, so it gets the expanded follow-up query

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder,
                 history: list[tuple[str, str]] | None = None) -> str:
        cands: list[tuple[float, int, str]] = []
        q = embedder.embed([question])[0]
        for n, (chunk, _) in enumerate(hits[:2], start=1):
            sents = split_sentences(chunk.text)
            if not sents:
                continue
            for s, v in zip(sents, embedder.embed(sents)):
                cands.append((float(v @ q), n, s))
        cands.sort(reverse=True)
        if not cands:
            return ""
        best = cands[0][0]
        keep = [c for c in cands[: self.max_sentences] if c[0] >= 0.85 * best]   # drop weaker filler sentences
        return " ".join(f"{s} [{n}]" for _, n, s in keep)


def _prompt(question: str, context: str, history: list[tuple[str, str]] | None) -> str:
    convo = ""
    if history:
        convo = "Earlier in this conversation:\n" + "\n".join(f"Q: {q}\nA: {a}" for q, a in history[-3:]) + "\n\n"
    return ("Answer the question using ONLY the numbered sources. Cite sources like [1]. "
            "Reply in the language of the question. If the sources do not contain the answer, "
            "reply exactly: NO_ANSWER.\n\n" f"{convo}Sources:\n{context}\n\nQuestion: {question}")


class AnthropicGenerator:
    """LLM generator with a grounding prompt. Needs ANTHROPIC_API_KEY; NOT run by offline tests."""

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder,
                 history: list[tuple[str, str]] | None = None) -> str:
        import httpx

        context = "\n\n".join(f"[{i}] ({c.doc_id}) {c.text}" for i, (c, _) in enumerate(hits[:4], start=1))
        prompt = _prompt(question, context, history)
        r = httpx.post("https://api.anthropic.com/v1/messages", timeout=60, json={
            "model": self.model, "max_tokens": 400, "messages": [{"role": "user", "content": prompt}]},
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"] if b["type"] == "text").strip()


class OllamaGenerator:
    """Grounded generation through Ollama (local or cloud). Same prompt contract as AnthropicGenerator."""

    def __init__(self, model: str | None = None, host: str | None = None, api_key: str | None = None,
                 transport=None):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY")
        self.transport = transport

    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder,
                 history: list[tuple[str, str]] | None = None) -> str:
        import httpx

        context = "\n\n".join(f"[{i}] ({c.doc_id}) {c.text}" for i, (c, _) in enumerate(hits[:4], start=1))
        prompt = _prompt(question, context, history)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with httpx.Client(timeout=180, transport=self.transport) as client:
            r = client.post(f"{self.host}/api/chat", headers=headers, json={
                "model": self.model, "stream": False, "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return (r.json().get("message", {}).get("content") or "").strip()


FOLLOW_UP = re.compile(r"^(and|also|what about|how about|და|ხოლო|რაც შეეხება|მაშინ)\b", re.I)


class SessionMemory:
    """Per-(user, session) conversation history, bounded in turns and sessions. Keyed by user so
    one person can never read another person's history by guessing a session id."""

    def __init__(self, max_turns: int = 6, max_sessions: int = 500):
        self.max_turns, self.max_sessions = max_turns, max_sessions
        self._data: "OrderedDict[tuple[str, str], list[tuple[str, str]]]" = OrderedDict()

    def get(self, user: str, session: str | None) -> list[tuple[str, str]]:
        return list(self._data.get((user, session), [])) if session else []

    def add(self, user: str, session: str | None, question: str, answer: str) -> None:
        if not session:
            return
        key = (user, session)
        turns = self._data.pop(key, [])
        turns.append((question, answer[:600]))
        self._data[key] = turns[-self.max_turns:]
        while len(self._data) > self.max_sessions:
            self._data.popitem(last=False)


def contextualize(question: str, history: list[tuple[str, str]]) -> tuple[str, bool]:
    """Short or follow-up questions ("and for contractors?") are retrieved together with the previous question."""
    if not history:
        return question, False
    if len(question.split()) <= 5 or FOLLOW_UP.match(question.strip()):
        return f"{history[-1][0]} {question}", True
    return question, False


class RAGService:
    """Hybrid retrieval (vectors + BM25, fused with reciprocal-rank fusion), a lightweight reranker,
    access-controlled search, conversation memory, and abstention when the evidence is weak."""

    def __init__(self, store: Store | None = None, embedder: Embedder | None = None,
                 generator: Generator | None = None, min_score: float = 0.25, top_k: int = 4,
                 hybrid: bool = True, strong_score: float = 0.45, min_coverage: float = 0.5,
                 candidates: int = 20):
        self.embedder = embedder or HashedNgramEmbedder()
        self.store = store or InMemoryStore()
        self.generator = generator or ExtractiveGenerator()
        self.min_score, self.top_k, self.hybrid = min_score, top_k, hybrid
        self.strong_score, self.min_coverage, self.candidates = strong_score, min_coverage, candidates
        self.lexical = BM25()
        self.lexical.add(self.store.all_chunks())          # pick up chunks already persisted (Postgres)
        self.memory = SessionMemory()

    # ---- ingestion ------------------------------------------------------ #
    def add_chunks(self, chunks: list[Chunk]) -> int:
        if chunks:
            self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
            self.lexical.add(chunks)
        return len(chunks)

    def ingest_directory(self, path: str | Path) -> int:
        return self.add_chunks(load_directory(path))

    def ingest_text(self, doc_id: str, text: str, acl: tuple[str, ...] = ()) -> int:
        """Add or replace a document."""
        self.delete_document(doc_id)
        return self.add_chunks(chunk_document(doc_id, text, acl=acl))

    def delete_document(self, doc_id: str) -> int:
        n = self.store.delete_doc(doc_id)
        self.lexical.remove_doc(doc_id)
        return n

    def documents(self, groups: set[str] | None = None) -> list[dict]:
        from .lexical import visible
        docs: dict[str, dict] = {}
        for c in self.store.all_chunks():
            if visible(c, groups):
                d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "chunks": 0, "acl": list(c.acl)})
                d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["doc_id"])

    # ---- retrieval ------------------------------------------------------ #
    def search(self, question: str, k: int | None = None, groups: set[str] | None = None) -> list[Hit]:
        k = k or self.top_k
        qv = self.embedder.embed([question])[0]
        vec = self.store.search(qv, self.candidates, groups)
        cos = {c.id: s for c, s in vec}
        chunks = {c.id: c for c, _ in vec}
        if not self.hybrid:
            return [Hit(c, s, 0.0, 0.0, s) for c, s in vec[:k]]

        lex = self.lexical.search(question, self.candidates, groups)
        bm = {c.id: s for c, s in lex}
        chunks.update({c.id: c for c, _ in lex})
        rrf: dict[str, float] = {}
        for ranking in ([c.id for c, _ in vec], [c.id for c, _ in lex]):      # reciprocal-rank fusion
            for rank, cid in enumerate(ranking, start=1):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60 + rank)
        fused = sorted(rrf, key=rrf.get, reverse=True)[: max(k * 3, 8)]

        missing = [i for i in fused if i not in cos]
        if missing:                                                   # found by keywords only: fetch their vectors
            for cid, v in self.store.vectors_for(missing).items():
                cos[cid] = float(v @ qv)
        hits = []
        for cid in fused:
            c = chunks[cid]
            cov = self.lexical.coverage(question, c)
            cosine = cos.get(cid, 0.0)
            hits.append(Hit(c, cosine, bm.get(cid, 0.0), cov, 0.6 * cosine + 0.3 * bm.get(cid, 0.0) + 0.1 * cov))
        hits.sort(key=lambda h: -h.score)                              # rerank: semantic + lexical + term coverage
        return hits[:k]

    def retrieve(self, question: str, k: int | None = None, groups: set[str] | None = None) -> list[tuple[Chunk, float]]:
        return [(h.chunk, h.score) for h in self.search(question, k, groups)]

    # ---- answering ------------------------------------------------------ #
    def _weak(self, top: Hit) -> bool:
        """Abstain when the semantic match is weak, or moderate but the keywords do not back it up."""
        if top.cosine < self.min_score:
            return True
        return self.hybrid and top.cosine < self.strong_score and top.coverage < self.min_coverage

    def answer(self, question: str, groups: set[str] | None = None, history: list[tuple[str, str]] | None = None) -> Answer:
        lang = language_of(question)
        query, ctx = contextualize(question, history or [])
        hits = self.search(query, groups=groups)
        if not hits or self._weak(hits[0]):                              # abstain instead of guessing
            return Answer(question, NO_ANSWER[lang], True, lang, contextualized=ctx,
                          confidence=self._conf(hits[0]) if hits else {})
        pairs = [(h.chunk, h.score) for h in hits]
        gen_q = query if getattr(self.generator, "uses_expanded_query", False) else question
        text = self.generator.generate(gen_q, pairs, self.embedder, history)
        if not text or text.strip() == "NO_ANSWER":
            return Answer(question, NO_ANSWER[lang], True, lang, contextualized=ctx, confidence=self._conf(hits[0]))
        cites = [Citation(i, h.chunk.doc_id, h.chunk.id, round(h.cosine, 3), h.chunk.text[:160])
                 for i, h in enumerate(hits[:3], 1)]
        return Answer(question, text, False, lang, cites, contextualized=ctx, confidence=self._conf(hits[0]))

    @staticmethod
    def _conf(h: Hit) -> dict:
        return {"cosine": round(h.cosine, 3), "bm25": round(h.bm25, 3), "coverage": round(h.coverage, 3)}

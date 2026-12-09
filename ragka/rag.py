"""RAG service: ingest -> retrieve -> answer with citations, or abstain when evidence is weak."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunking import Chunk, load_directory, split_sentences
from .embeddings import Embedder, HashedNgramEmbedder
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


class Generator(Protocol):
    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder) -> str: ...


class ExtractiveGenerator:
    """Offline generator: returns the most question-relevant sentence(s) verbatim from the sources.
    Cannot hallucinate by construction, which makes it a good baseline to compare an LLM against."""

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder) -> str:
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


class AnthropicGenerator:
    """LLM generator with a grounding prompt. Needs ANTHROPIC_API_KEY; NOT run by offline tests."""

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder) -> str:
        import httpx

        context = "\n\n".join(f"[{i}] ({c.doc_id}) {c.text}" for i, (c, _) in enumerate(hits[:4], start=1))
        prompt = (
            "Answer the question using ONLY the numbered sources. Cite sources like [1]. "
            "Reply in the language of the question. If the sources do not contain the answer, "
            "reply exactly: NO_ANSWER.\n\n" f"Sources:\n{context}\n\nQuestion: {question}")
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

    def generate(self, question: str, hits: list[tuple[Chunk, float]], embedder: Embedder) -> str:
        import httpx

        context = "\n\n".join(f"[{i}] ({c.doc_id}) {c.text}" for i, (c, _) in enumerate(hits[:4], start=1))
        prompt = (
            "Answer the question using ONLY the numbered sources. Cite sources like [1]. "
            "Reply in the language of the question. If the sources do not contain the answer, "
            "reply exactly: NO_ANSWER.\n\n" f"Sources:\n{context}\n\nQuestion: {question}")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with httpx.Client(timeout=180, transport=self.transport) as client:
            r = client.post(f"{self.host}/api/chat", headers=headers, json={
                "model": self.model, "stream": False, "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return (r.json().get("message", {}).get("content") or "").strip()


class RAGService:
    def __init__(self, store: Store | None = None, embedder: Embedder | None = None,
                 generator: Generator | None = None, min_score: float = 0.25, top_k: int = 4):
        self.embedder = embedder or HashedNgramEmbedder()
        self.store = store or InMemoryStore()
        self.generator = generator or ExtractiveGenerator()
        self.min_score, self.top_k = min_score, top_k

    def ingest_directory(self, path: str | Path) -> int:
        chunks = load_directory(path)
        self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
        return len(chunks)

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        return self.store.search(self.embedder.embed([question])[0], k or self.top_k)

    def answer(self, question: str) -> Answer:
        lang = language_of(question)
        hits = self.retrieve(question)
        if not hits or hits[0][1] < self.min_score:                     # abstain instead of guessing
            return Answer(question, NO_ANSWER[lang], True, lang)
        text = self.generator.generate(question, hits, self.embedder)
        if not text or text.strip() == "NO_ANSWER":
            return Answer(question, NO_ANSWER[lang], True, lang)
        cites = [Citation(i, c.doc_id, c.id, round(s, 3), c.text[:160]) for i, (c, s) in enumerate(hits[:3], 1)]
        return Answer(question, text, False, lang, cites)

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragka import eval as rag_eval
from ragka.api import create_app
from ragka.chunking import chunk_document
from ragka.embeddings import HashedNgramEmbedder
from ragka.rag import RAGService, language_of

DOCS = Path(__file__).resolve().parents[1] / "ragka" / "sample_docs"


@pytest.fixture(scope="module")
def svc():
    s = RAGService()
    s.ingest_directory(DOCS)
    return s


def test_chunking_keeps_heading_and_respects_size():
    text = "# Title\n\n" + " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_document("d", text, max_chars=200)
    assert len(chunks) > 1 and all(len(c.text) <= 200 for c in chunks)
    assert all(c.heading == "Title" for c in chunks)


def test_language_detection():
    assert language_of("რამდენი დღე შვებულება მაქვს?") == "ka"
    assert language_of("How many days?") == "en"


def test_embeddings_are_normalised_and_handle_georgian_inflection():
    e = HashedNgramEmbedder()
    v = e.embed(["შვებულება", "შვებულების"])            # two surface forms of one word
    assert abs(float(v[0] @ v[0]) - 1) < 1e-5
    assert float(v[0] @ v[1]) > 0.4                      # shared stem still similar
    assert e.embed([""])[0].sum() == 0                   # empty text does not crash


def test_georgian_question_retrieves_right_document(svc):
    hits = svc.retrieve("რა არის სასტუმროს ღამისთევის ლიმიტი?", 1)
    assert hits[0][0].doc_id == "expense_policy_ka"


def test_answer_has_citations_and_fact(svc):
    a = svc.answer("რამდენი დღე ანაზღაურებადი შვებულება აქვს თანამშრომელს წელიწადში?")
    assert not a.abstained and "24" in a.text and a.citations and a.citations[0].doc_id == "leave_policy_ka"


def test_abstains_on_unrelated_question(svc):
    a = svc.answer("როგორია ამინდი თბილისში?")
    assert a.abstained and a.language == "ka" and not a.citations


def test_eval_regression_floor():
    """Guards against retrieval regressions. Floors are deliberately below current scores."""
    s = RAGService()
    s.ingest_directory(DOCS)
    r = rag_eval.score(s, rag_eval.SAME_LANGUAGE)
    assert r["hit@1"] >= 0.9 and r["answer_ok"] >= 0.9
    assert rag_eval.abstain_rate(s)[0] >= 0.8


def test_known_limitation_cross_lingual_is_not_solved(svc):
    """Documented limitation: n-gram embedder cannot match across languages. If this ever
    starts passing, a multilingual embedder was added - update the README accordingly."""
    r = rag_eval.score(svc, rag_eval.CROSS_LINGUAL)
    assert r["hit@1"] < 1.0


def test_api(svc):
    client = TestClient(create_app(svc))
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/ask", json={"question": "How long must passwords be?"})
    assert r.status_code == 200 and "14" in r.json()["text"] and r.json()["citations"]
    assert client.post("/ask", json={"question": "x"}).status_code == 422


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="needs PostgreSQL with pgvector (see docker-compose.yml)")
def test_pgvector_integration():
    from ragka.store import PgVectorStore

    s = RAGService()
    s.store = PgVectorStore(os.environ["DATABASE_URL"], s.embedder.dim)
    s.ingest_directory(DOCS)
    assert s.retrieve("How long must passwords be?", 1)[0][0].doc_id == "data_security_en"

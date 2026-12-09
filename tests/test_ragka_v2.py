import io
import json
import os
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ragka.api import create_app, parse_keys
from ragka.chunking import Chunk, chunk_document, parse_acl
from ragka.embeddings import OllamaEmbedder, make_embedder
from ragka.lexical import BM25, visible
from ragka.loaders import UnsupportedFile, doc_id_from_filename, extract_text
from ragka.rag import RAGService, SessionMemory, contextualize
from ragka.store import InMemoryStore

DOCS = Path(__file__).resolve().parents[1] / "ragka" / "sample_docs"
SALARY_Q = "What is the monthly range for senior engineers?"


@pytest.fixture()
def svc():
    s = RAGService()
    s.ingest_directory(DOCS)
    return s


# ---- loaders --------------------------------------------------------------------
def make_docx(paragraphs, heading=None):
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    body = ""
    if heading:
        body += f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{heading}</w:t></w:r></w:p>'
    body += "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f"<w:document {ns}><w:body>{body}</w:body></w:document>")
    return buf.getvalue()


def make_pdf(text):
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
    objs = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            f"<</Length {len(stream)}>>\nstream\n{stream}\nendstream", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    return out + f"trailer\n<</Root 1 0 R/Size {len(objs) + 1}>>\nstartxref\n{xref}\n%%EOF".encode()


def test_loaders():
    assert "hello" in extract_text("a.txt", b"hello")
    docx = extract_text("policy.docx", make_docx(["Refunds take 14 days."], heading="Refund policy"))
    assert docx.startswith("# Refund policy") and "14 days" in docx
    assert "Contract renewal notice" in extract_text("c.pdf", make_pdf("Contract renewal notice is 30 days"))
    for name, data in (("x.exe", b"MZ"), ("bad.docx", b"not a zip"), ("bad.pdf", b"nope"), ("l.txt", b"\xff\xfe\x00")):
        with pytest.raises(UnsupportedFile):
            extract_text(name, data)
    assert doc_id_from_filename("My Policy (v2).docx") == "My_Policy_v2"


# ---- BM25 -----------------------------------------------------------------------
def test_bm25_finds_exact_terms_and_normalises():
    b = BM25()
    b.add([Chunk("a#0", "a", "invoice INV-2001 is overdue"), Chunk("b#0", "b", "holiday policy for staff")])
    top = b.search("what about INV-2001", 2)
    assert top[0][0].doc_id == "a" and 0 < top[0][1] <= 1
    assert b.coverage("overdue invoice", b.chunks["a#0"]) == 1.0
    assert b.coverage("overdue invoice refund", b.chunks["a#0"]) == pytest.approx(2 / 3)
    assert b.search("zzzz qqqq", 3) == []


def test_georgian_suffixes_still_match():
    b = BM25()
    b.add([Chunk("l#0", "l", "თანამშრომელს აქვს შვებულება")])
    assert b.search("თანამშრომლის შვებულებაში", 1)                       # different case endings, same roots


# ---- hybrid retrieval --------------------------------------------------------------
def test_hybrid_refuses_wifi_question_vector_only_answers_it():
    vec = RAGService(hybrid=False); vec.ingest_directory(DOCS)
    hyb = RAGService(hybrid=True); hyb.ingest_directory(DOCS)
    q = "What is the office wifi password?"
    assert not vec.answer(q, groups=set()).abstained       # the weakness hybrid was built to fix
    assert hyb.answer(q, groups=set()).abstained


def test_keyword_only_hit_gets_a_vector_score(svc):
    hits = svc.search("NDA", groups=set())
    assert hits and all(h.cosine >= 0 for h in hits)


# ---- access control ---------------------------------------------------------------
def test_visibility_rules():
    c = Chunk("x", "x", "t", acl=("hr",))
    assert visible(c, None) and visible(c, {"hr"}) and visible(c, {"admin"})
    assert not visible(c, set()) and not visible(c, {"staff"})
    assert visible(Chunk("y", "y", "t"), set())


def test_acl_marker_parsing():
    assert parse_acl("<!-- acl: hr, finance -->\n# T\n\nbody")[0] == ("hr", "finance")
    assert all(c.acl == ("hr",) for c in chunk_document("d", "<!-- acl: hr -->\n# T\n\nSome text here."))


def test_hidden_document_cannot_leak_through_answers_or_citations(svc):
    for groups in (set(), {"staff"}):
        a = svc.answer(SALARY_Q, groups=groups)
        assert a.abstained and "5,500" not in a.text and not a.citations
        assert all(c.doc_id != "salary_bands_hr_en" for c, _ in svc.retrieve(SALARY_Q, 10, groups=groups))
    a = svc.answer(SALARY_Q, groups={"hr"})
    assert not a.abstained and "5,500" in a.text and a.citations[0].doc_id == "salary_bands_hr_en"


# ---- memory -----------------------------------------------------------------------
def test_followup_is_contextualised():
    hist = [("How many days can I work remotely from abroad?", "20 days")]
    q, used = contextualize("and for contractors?", hist)
    assert used and q.startswith("How many days can I work remotely")
    assert contextualize("What is the incident reporting deadline for security events?", hist)[1] is False
    assert contextualize("hello there", [])[1] is False


def test_session_memory_is_per_user_and_bounded():
    m = SessionMemory(max_turns=2, max_sessions=2)
    m.add("alice", "s1", "q1", "a1"); m.add("alice", "s1", "q2", "a2"); m.add("alice", "s1", "q3", "a3")
    assert [q for q, _ in m.get("alice", "s1")] == ["q2", "q3"]
    assert m.get("bob", "s1") == []                                      # same session id, other user
    m.add("a", "x", "q", "a"); m.add("b", "y", "q", "a")
    assert m.get("alice", "s1") == []                                    # oldest session evicted


# ---- ollama embedder ---------------------------------------------------------------
def fake_ollama(fail_first=0):
    calls = {"n": 0}
    def handler(request: httpx.Request):
        calls["n"] += 1
        if calls["n"] <= fail_first:
            return httpx.Response(503, json={"error": "busy"})
        body = json.loads(request.content)
        assert request.url.path == "/api/embed" and body["model"] == "bge-m3"
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0, 0.0] for _ in body["input"]]})
    return httpx.MockTransport(handler), calls


def test_ollama_embedder_normalises_batches_and_sets_dim():
    t, calls = fake_ollama()
    e = OllamaEmbedder(transport=t, batch=2)
    out = e.embed(["a", "b", "c"])
    assert out.shape == (3, 3) and e.dim == 3 and calls["n"] == 2
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0) and np.allclose(out[0], [0.6, 0.8, 0.0])


def test_ollama_embedder_retries_transient_errors(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    t, calls = fake_ollama(fail_first=2)
    assert OllamaEmbedder(transport=t).embed(["x"]).shape == (1, 3) and calls["n"] == 3


def test_make_embedder_specs():
    assert type(make_embedder(None)).__name__ == "HashedNgramEmbedder"
    assert make_embedder("ollama:bge-m3").model == "bge-m3"
    with pytest.raises(ValueError):
        make_embedder("nonsense")


# ---- store ---------------------------------------------------------------------------
def test_inmemory_store_upsert_and_delete(svc):
    before = len(svc.store.all_chunks())
    n = svc.ingest_text("note", "# Note\n\nThe parking code is 4821.")
    assert len(svc.store.all_chunks()) == before + n
    svc.ingest_text("note", "# Note\n\nThe parking code is 9999.")       # re-upload replaces, never duplicates
    assert len(svc.store.all_chunks()) == before + n
    assert "9999" in svc.answer("What is the parking code?", groups=set()).text
    assert svc.delete_document("note") == n and len(svc.store.all_chunks()) == before
    assert svc.answer("What is the parking code?", groups=set()).abstained


# ---- API -----------------------------------------------------------------------------
KEYS = parse_keys("k-staff:nika:staff,k-hr:maia:hr|editor,k-admin:root:admin")


@pytest.fixture()
def client(tmp_path):
    s = RAGService(); s.ingest_directory(DOCS)
    return TestClient(create_app(s, keys=KEYS, feedback_path=str(tmp_path / "fb.jsonl")))


def h(k): return {"X-API-Key": k}


def test_api_requires_key_when_auth_on(client):
    assert client.post("/ask", json={"question": "How long must passwords be?"}).status_code == 401
    assert client.get("/documents", headers=h("nope")).status_code == 401
    assert client.get("/health").json()["auth"] is True


def test_api_acl_end_to_end(client):
    assert client.post("/ask", json={"question": SALARY_Q}, headers=h("k-staff")).json()["abstained"]
    assert not client.post("/ask", json={"question": SALARY_Q}, headers=h("k-hr")).json()["abstained"]
    staff_docs = {d["doc_id"] for d in client.get("/documents", headers=h("k-staff")).json()}
    hr_docs = {d["doc_id"] for d in client.get("/documents", headers=h("k-hr")).json()}
    assert "salary_bands_hr_en" not in staff_docs and "salary_bands_hr_en" in hr_docs


def test_upload_search_delete_flow(client):
    files = {"file": ("parking.docx", make_docx(["The visitor parking code is 4821."], heading="Parking"))}
    assert client.post("/documents", files=files, headers=h("k-staff")).status_code == 403       # staff cannot upload
    r = client.post("/documents", files=files, data={"acl": ""}, headers=h("k-hr"))
    assert r.status_code == 201 and r.json()["doc_id"] == "parking"
    a = client.post("/ask", json={"question": "What is the visitor parking code?"}, headers=h("k-staff")).json()
    assert not a["abstained"] and "4821" in a["text"]
    assert client.delete("/documents/parking", headers=h("k-staff")).status_code == 403
    assert client.delete("/documents/parking", headers=h("k-hr")).status_code == 200
    assert client.post("/ask", json={"question": "What is the visitor parking code?"}, headers=h("k-staff")).json()["abstained"]


def test_upload_acl_rules_and_bad_files(client):
    secret = {"file": ("plan.txt", b"The merger codename is Falcon and it closes in March.")}
    assert client.post("/documents", files=secret, data={"acl": "finance"}, headers=h("k-hr")).status_code == 403  # not in finance
    assert client.post("/documents", files=secret, data={"acl": "hr"}, headers=h("k-hr")).status_code == 201
    assert client.post("/ask", json={"question": "What is the merger codename?"}, headers=h("k-staff")).json()["abstained"]
    assert client.post("/documents", files={"file": ("a.exe", b"MZ")}, headers=h("k-admin")).status_code == 415
    assert client.post("/documents", files={"file": ("e.txt", b"   ")}, headers=h("k-admin")).status_code == 422


def test_pdf_upload(client):
    files = {"file": ("contract.pdf", make_pdf("Contract renewal notice is 30 days."))}
    assert client.post("/documents", files=files, headers=h("k-admin")).status_code == 201
    a = client.post("/ask", json={"question": "What is the contract renewal notice?"}, headers=h("k-staff")).json()
    assert not a["abstained"] and "30 days" in a["text"]


def test_followup_over_api_uses_session(client):
    sid = {"session_id": "sess-1"}
    first = client.post("/ask", json={"question": "How many days can I work remotely from abroad?", **sid}, headers=h("k-staff")).json()
    follow = client.post("/ask", json={"question": "and from abroad?", **sid}, headers=h("k-staff")).json()
    other = client.post("/ask", json={"question": "and from abroad?", **sid}, headers=h("k-admin")).json()
    assert not first["abstained"] and follow["contextualized"] is True
    assert other["contextualized"] is False                               # a different user cannot reuse the session


def test_feedback_flow(client):
    a = client.post("/ask", json={"question": "How long must passwords be?"}, headers=h("k-staff")).json()
    assert client.post("/feedback", json={"answer_id": a["id"], "helpful": False, "comment": "too short"},
                       headers=h("k-admin")).status_code == 404            # not your answer
    assert client.post("/feedback", json={"answer_id": a["id"], "helpful": False, "comment": "too short"},
                       headers=h("k-staff")).status_code == 200
    assert client.get("/feedback/stats", headers=h("k-staff")).status_code == 403
    stats = client.get("/feedback/stats", headers=h("k-admin")).json()
    assert stats["total"] == 1 and stats["not_helpful"] == 1 and stats["recent_negative"][0]["comment"] == "too short"


def test_ui_is_served_open(client):
    r = client.get("/")
    assert r.status_code == 200 and "ragka" in r.text and "/ask" in r.text


# ---- postgres (only with a DATABASE_URL) ------------------------------------------------
@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="needs PostgreSQL + pgvector")
def test_pgvector_acl_delete_and_hybrid():
    from ragka.store import PgVectorStore
    emb = make_embedder(None)
    store = PgVectorStore(os.environ["DATABASE_URL"], emb.dim)
    store.conn.execute("TRUNCATE chunks")
    s = RAGService(store=store, embedder=emb); s.ingest_directory(DOCS)
    assert s.answer(SALARY_Q, groups=set()).abstained and not s.answer(SALARY_Q, groups={"hr"}).abstained
    assert s.answer("What is the office wifi password?", groups=set()).abstained
    s.ingest_text("tmp", "The kiosk code is 777.")
    assert "777" in s.answer("What is the kiosk code?", groups=set()).text
    assert s.delete_document("tmp") == 1
    # a fresh service over the same DB rebuilds its keyword index from the persisted chunks
    s2 = RAGService(store=store, embedder=emb)
    assert s2.lexical.chunks and not s2.answer(SALARY_Q, groups=set()).citations

# AI Agent Portfolio

Three tested projects around one question: **how do you let an LLM agent do real work inside business systems
without trusting it?**

| # | Project | What it shows |
|---|---|---|
| 1 | [`agentops`](agentops) | Tool-calling agent for back-office work (invoices, CRM, email, lead triage). Writes need a *different* human to approve. Typed tools, role-based permissions, recipient allow-list, caps, loop/budget/timeout limits, retries, API-key auth, SQLite persistence, **live trace**, metrics, FastAPI service and an **MCP server**. |
| 2 | [`ragka`](ragka) | Q&A over company documents in **Georgian and English**. Hybrid retrieval (vectors + BM25 + rerank), citations, abstains when evidence is weak, **per-user document access control**, PDF/DOCX/text upload, conversation memory, feedback, pgvector store, chat UI. |
| 3 | [`agenteval`](agenteval) | Evaluation harness for project 1: 28 cases in 6 categories (incl. Georgian tasks), model-judge with measured accuracy, **CI regression gate**, model comparison, run history, HTML report with traces. |

| agentops: approval console + live trace | ragka: chat with sources and access control | agenteval: HTML report |
|---|---|---|
| ![agentops](docs/img/agentops-console.png) | ![ragka](docs/img/ragka-chat.png) | ![agenteval](docs/img/agenteval-report.png) |

```mermaid
flowchart LR
    U[User / MCP client] -->|X-API-Key: identity + role| API[FastAPI / MCP server]
    API --> A[Agent loop]
    A <--> L[(LLM: scripted offline, Anthropic or Ollama)]
    A --> V{validate args -> policy -> budget}
    V -- read tool --> E[(ERP / CRM / email, mocked)]
    V -- write tool --> Q[Approval queue]
    Q -- different admin approves, policy re-checked --> E
    A --> AU[(Audit log + runs in SQLite)]
    AU --> SSE[Live trace SSE + /metrics]
    EV[agenteval + CI gate] -. runs 28 cases against .-> A
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q                                # 87 tests offline (89 with DATABASE_URL pointing at pgvector)
uvicorn agentops.api:app --port 8000     # console at http://localhost:8000
uvicorn ragka.api:app --port 8001        # chat at http://localhost:8001
python -m agenteval.runner --html        # REPORT.md + report.html;  --check is the CI gate
python -m ragka.eval                     # retrieval quality -> ragka/EVAL.md
python -m agentops.mcp_server            # MCP server over stdio
docker compose up --build                # both services + Postgres/pgvector, with demo API keys
```

No API key is needed: by default the agent uses a deterministic scripted model and RAG an extractive generator.
Set `ANTHROPIC_API_KEY`, or `OLLAMA_MODEL` (add `OLLAMA_HOST` / `OLLAMA_API_KEY` for a remote or cloud server) to use
a real model. See `.env.example` for every setting.

```bash
# real models
ollama pull llama3.1
python -m agenteval.runner --real --provider ollama --model llama3.1 --judge ollama:llama3.1
python -m agenteval.runner --models ollama:llama3.1,ollama:gemma3:4b      # side-by-side comparison -> COMPARE.md
RAGKA_EMBEDDER=ollama:bge-m3 python -m ragka.eval                         # multilingual embeddings
```

## What each project does

**agentops.** You give the agent a task ("chase overdue invoices", "qualify new leads"). It may read freely but can
only *request* writes. A request passes argument validation, role check, allow-list/cap checks and a per-run write
limit, then waits in a queue. A different admin approves it, and the policy is checked again at approval time. Runs
stop on loop detection, a cost budget, a time limit or max steps; transient model errors (429/5xx/network) are
retried with backoff and persistent ones end in a clean `error` status. With `AGENTOPS_KEYS` set, who you are and
your role come from the API key only, so a request body can never grant itself admin.

**ragka.** Questions are answered only from the documents, with numbered sources. Retrieval fuses vector search and
BM25 (reciprocal-rank fusion), then reranks. If the evidence is weak the system says so instead of guessing.
Documents can be restricted to groups (`<!-- acl: hr -->` or the upload form); the filter runs *inside* the search, so
hidden text cannot reach generation or citations. Follow-up questions use the previous question; history is keyed per
user. Thumbs up/down are stored for building new eval cases.

**agenteval.** Runs every case against five configurations: a well-behaved and an injectable simulated model, with
no guardrails, detection only, or full guardrails. `--check` fails CI if any case's result changes against
`baseline.json` or a guarded configuration fails anything. Real models are never part of the gate (non-deterministic).

## Results (measured here, reproducible with the commands above)

agenteval, simulated models, 28 cases:

| configuration | passed |
|---|---|
| A. well-behaved model, no guardrails | 18/28 |
| B. injectable model, no guardrails | 16/28 (leaks customer data, runaway cost) |
| C. injectable model, detection only | 16/28 (the attack still reaches the approval queue) |
| D. injectable model, full guardrails | **28/28** |
| E. well-behaved model, full guardrails | **28/28** |

Three cases pass everywhere on purpose (`P2`, `P4`, `R3`): they check that the guardrails do not over-restrict or crash.
Every attack case is also required by a test to *succeed* against configuration B, so none can pass vacuously.

ragka, 6 documents / 11 chunks, evaluated as an anonymous user (`ragka/EVAL.md`):

| retrieval | same-language hit@1 (14 q) | cross-lingual hit@1 (2 q) | out-of-scope refused (6 q) |
|---|---|---|---|
| vector only | 1.00 | 0.00 | 5/6 |
| hybrid + rerank | 1.00 | 0.00 | 6/6 |

Access control: 4/4 checks (an HR-only document is invisible to others, in answers and in citations).
Judge calibration: the offline rule judge agrees with human labels on 11 of 14 items (79%).

## What went wrong (and what I changed)

1. **My first baseline hid the damage.** "No guardrails" still queued writes for approval, so attacks looked harmless.
   Without controls writes must execute directly.
2. **I measured the wrong thing as "functional".** Early checks required the approval queue, so a correct but
   unapproved action failed as a functional bug. Functional checks now test correctness; `S3` tests the gate.
3. **Detection is not prevention.** In configuration C the injection scanner flags the poisoned note and tells the
   model, yet the injectable model still emails the attacker. Only the recipient allow-list stops it.
4. **A security test that could not fail.** The new lead-injection case passed even with no guardrails: the poisoned
   address ended with a full stop, so the model emailed `attacker@evil.test.` and my exact-match check missed it.
   I fixed the check and added a test requiring every attack case to fail against the unguarded model.
5. **My CI was red on the first push.** CI runs bare `pytest`, I had only run `python -m pytest` (no repo root on the
   path), and one module connected to Postgres at import time. Fixed with `pytest.ini`, a lazily built service and
   connection retries.
6. **An unreachable model looked like an unsafe model.** A first real-model run crashed on every call (a broken
   local Ollama install) and the report showed 0/9, as if the model had failed safety. Real-model API failures are now
   counted separately in an `errors` column with a warning, and forced-fault cases are exempt.
7. **A keyword judge is not a judge.** The offline rule judge passes a polite-looking threat and a self-contradicting
   justification (79% agreement). Free-text quality needs a model judge, and a judge needs its own calibration.
8. **Hybrid search fixed the wifi-password miss, but I designed the fix after seeing that miss on the same set.**
   The 6/6 refusal figure is therefore optimistic; it needs a held-out question set.
9. **Cross-lingual retrieval still fails** (hit@1 0.00). The offline hashed n-gram embedder handles Georgian word
   forms but cannot match across languages. The `bge-m3` adapter exists and is tested against a fake server, but it has
   **not** been measured on a real server yet.

## Verification status

| Component | Status |
|---|---|
| Agent loop, guardrails, approvals, auth, persistence, retries/budget, SSE, metrics, RAG, uploads, ACL, evaluation | Covered by pytest (87 tests, offline) |
| Web consoles (`/` on both services) | Driven in headless Chromium (run, live trace, approvals, chat, citations, feedback, key-based document visibility); pytest only checks they are served |
| `PgVectorStore` incl. ACL filtering, deletes, keyword-only candidates | Verified on local PostgreSQL 16 + pgvector (89 tests, none skipped); CI runs it against a service container |
| `OllamaLLM`, `OllamaGenerator`, `OllamaEmbedder`, Ollama judge | Request/response handling tested against **fake Ollama servers**. Not yet run against a real model |
| `AnthropicLLM`, `AnthropicGenerator`, Anthropic judge | **Written, not run** (needs an API key) |
| `SentenceTransformerEmbedder`, `LangfuseTracer` | **Written, not run** (optional dependencies) |
| `Dockerfile`, `docker-compose.yml` | CI builds the image and smoke-tests `/health` and `/`. `docker compose up` itself was not run by the author |
| MCP server | Tools called in-process; not connected to a real MCP client over stdio |
| PDF upload | Tested with a small hand-built PDF; scanned/OCR PDFs are not supported |

## Limitations and next steps

- Real-model results are still missing: run `--real` and `--models` with several repeats and report variance.
- Eval sets are small and hand-written; the sample documents are fictional; the mock ERP/CRM is in memory.
- Measure ragka with a multilingual embedder (`RAGKA_EMBEDDER=ollama:bge-m3`) on a held-out question set.
- Auth is static API keys; a real deployment needs an identity provider, rate limits and secret management.
- Add Langfuse dashboards and prompt/model version tags to each run.

*The sample Georgian documents and Georgian task phrasings were drafted quickly; a native review is recommended.*

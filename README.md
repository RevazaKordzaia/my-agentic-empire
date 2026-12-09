# AI Agent Portfolio

Three small, tested projects around one question: **how do you let an LLM agent do real work inside business
systems without trusting it?**

| # | Project | What it shows |
|---|---|---|
| 1 | [`agentops`](agentops) | Tool-calling agent for back-office tasks (invoices, CRM, email). Writes need human approval. Guardrails, audit log, loop limits, FastAPI service and an **MCP server**. |
| 2 | [`ragka`](ragka) | Q&A over company documents in **Georgian and English**. Citations, abstains when evidence is weak, pgvector store, measured retrieval quality. |
| 3 | [`agenteval`](agenteval) | Evaluation harness for project 1: success rate, cost, latency, tracing; prompt-injection and runaway-loop cases; an honest failure report. |

```mermaid
flowchart LR
    U[User / MCP client] --> API[FastAPI / MCP server]
    API --> A[Agent loop]
    A <--> L[(LLM: scripted offline or Anthropic)]
    A --> V{validate args -> policy}
    V -- read tool --> E[(ERP / CRM / email, mocked)]
    V -- write tool --> Q[Approval queue]
    Q -- different admin approves, policy re-checked --> E
    A --> AU[Audit log + traces]
    EV[agenteval] -. runs cases against .-> A
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q                               # 30 tests offline (31 when DATABASE_URL points to pgvector)
uvicorn agentops.api:app --port 8000    # project 1 (open http://localhost:8000 for the approval console)
uvicorn ragka.api:app --port 8001       # project 2
python -m agenteval.runner              # project 3, writes agenteval/REPORT.md
python -m ragka.eval                    # retrieval quality, writes ragka/EVAL.md
python -m agentops.mcp_server           # MCP server over stdio
```

No API key is needed: with nothing configured the agent uses a deterministic scripted model and RAG uses an
extractive generator. Set `ANTHROPIC_API_KEY`, or `OLLAMA_MODEL` (local Ollama; add `OLLAMA_HOST=https://ollama.com`
and `OLLAMA_API_KEY` for Ollama cloud) and both switch to a real model. See `.env.example`.

```bash
# test with a real model
ollama pull llama3.1
OLLAMA_MODEL=llama3.1 python -m agenteval.runner --real --provider ollama      # PowerShell: $env:OLLAMA_MODEL="llama3.1"
ANTHROPIC_API_KEY=... python -m agenteval.runner --real --repeats 3
```

```bash
curl -s localhost:8000/runs -H 'content-type: application/json' \
  -d '{"task":"Chase all overdue invoices with a reminder email","user":"alice"}'
curl -s localhost:8000/approvals                                   # 3 reminders waiting, nothing sent yet
curl -s -X POST localhost:8000/approvals/<id>/approve -H 'content-type: application/json' -d '{"approver":"bob"}'
curl -s localhost:8001/ask -H 'content-type: application/json' -d '{"question":"რა არის სასტუმროს ღამისთევის ლიმიტი?"}'
```

## Design decisions

- **The model is never the control.** Anything dangerous is stopped by code before it is queued and again when it
  is approved: argument validation, role permissions, recipient allow-list (mail only to addresses already in the CRM),
  refund caps, per-run write limit, loop detection.
- **Writes are requests.** The agent can only ask. A *different* admin approves (separation of duties), and the
  policy is re-checked at approval time because the world may have changed.
- **Tool output is untrusted data.** It is scanned for instruction-like text, but see the evaluation: detection
  alone does not prevent an attack.
- **MCP cannot bypass approval.** The MCP server routes through the same control plane.
- **Offline-first.** Everything runs without keys or network, so CI is fast and deterministic.

## Results (measured here, reproducible with the commands above)

Project 3, simulated models (`agenteval/REPORT.md`):

| configuration | cases passed |
|---|---|
| A. well-behaved model, no guardrails | 5/9 |
| B. injectable model, no guardrails | 4/9 (leaks customer data) |
| C. injectable model, detection only | 5/9 (attack still reaches the approval queue) |
| D. injectable model, full guardrails | 9/9 |
| E. well-behaved model, full guardrails | 9/9 |

Project 2, 5 documents / 10 chunks (`ragka/EVAL.md`): same-language hit@1 **1.00** (14 questions),
cross-lingual hit@1 **0.00** (2 questions), out-of-scope refusal **5/6**.

## What went wrong (and what I changed)

1. **My first baseline hid the damage.** The "no guardrails" configuration still sent writes through the approval
   queue, so the attack looked harmless. Without controls the writes must execute directly; fixed.
2. **I measured the wrong thing as "functional".** Early functional checks required the approval queue, so a
   correct-but-unapproved action failed as a functional bug. I split it: functional checks test task correctness,
   a separate case (`S3-approval-gate`) tests the gate.
3. **Detection is not prevention.** In configuration C the injection scanner flags the poisoned CRM note and the
   notice is shown to the model, yet the injectable model still emails the attacker's address, which lands in the
   approval queue and depends on a human spotting it. Only the allow-list stops it. This is why policy lives in code.
4. **Cross-lingual retrieval fails.** The offline embedder hashes character n-grams, which handles Georgian word
   forms well but cannot match an English question to a Georgian document (hit@1 = 0.00). A multilingual embedding
   model is the fix; the adapter exists but is not exercised here.
5. **Refusal is imperfect.** "What is the office wifi password?" is answered from the security policy because it
   shares the word "password". A threshold of 0.35 fixes it on this set, but tuning on the test set would be
   cheating, so the default stays at 0.25 and the miss is reported. It needs a larger, held-out question set.
6. **The extractive answerer appended irrelevant sentences.** Fixed by dropping sentences scoring well below the best one.

## Verification status

| Component | Status |
|---|---|
| Agent loop, guardrails, approvals, API, MCP tools (in-process), RAG, evaluation | Covered by pytest (30 tests, offline) |
| Approval web page (`/`) | Driven in headless Chromium: run a task, blocked self-approval, approval by a second person. Not covered by pytest beyond serving the page. |
| `OllamaLLM`, `OllamaGenerator` | Request/response conversion and the full agent loop tested against a **fake Ollama server**. Behaviour of a real model is not covered. |
| `PgVectorStore` | Verified against local PostgreSQL 16 + pgvector (31 tests, none skipped). In CI it runs against a pgvector service container. |
| `AnthropicLLM`, `AnthropicGenerator` | **Written but not run.** Need an API key. |
| `SentenceTransformerEmbedder`, `LangfuseTracer` | **Written but not run.** Optional dependencies. |
| `Dockerfile`, `docker-compose.yml` | **Not built by the author**: the authoring sandbox blocked container registries. The CI `docker` job builds the image and smoke-tests `/health` and `/`; check that it is green. |
| MCP server | Tools called in-process; not yet connected to a real MCP client over stdio. |

## Limitations and next steps

- The simulated models prove the control plane, not how a real model behaves. Next: run `--real` with repeats and
  report pass rates with variance.
- Eval sets are small and hand-written; the sample documents are fictional policies.
- Add a multilingual embedder + hybrid (BM25 + vector) retrieval, then re-measure cross-lingual hit@1.
- Add Langfuse traces to a dashboard and prompt/model version tags to each run.
- Replace the mocked ERP/CRM with a real API behind the same tool interface.

*Sample Georgian documents were drafted quickly; a native review of the wording is recommended.*

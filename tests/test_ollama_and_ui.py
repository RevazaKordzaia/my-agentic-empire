import json

import httpx
from fastapi.testclient import TestClient

from agentops.agent import Agent
from agentops.api import create_app
from agentops.approvals import ApprovalQueue
from agentops.audit import AuditLog
from agentops.environment import Environment
from agentops.llm import OllamaLLM, ScriptedLLM
from ragka.rag import OllamaGenerator, RAGService


def fake_ollama(script):
    """A fake Ollama server: returns the scripted message for each successive /api/chat call."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        seen.append({"body": body, "auth": request.headers.get("authorization")})
        msg = script[min(len(seen) - 1, len(script) - 1)]
        return httpx.Response(200, json={"message": msg, "prompt_eval_count": 50, "eval_count": 10})

    return httpx.MockTransport(handler), seen


def test_ollama_llm_full_agent_loop_against_fake_server():
    script = [
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "list_invoices", "arguments": {"status": "overdue"}}}]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "send_email", "arguments":
            json.dumps({"to": "finance@kolkhida.example", "subject": "Reminder", "body": "Please pay."})}}]},   # string args
        {"role": "assistant", "content": "Prepared one reminder."},
    ]
    transport, seen = fake_ollama(script)
    env = Environment.seed(); audit = AuditLog(); q = ApprovalQueue(env, audit)
    llm = OllamaLLM(model="llama3.1", host="http://fake", api_key="secret", transport=transport)
    run = Agent(llm, env, q, audit).run("Chase overdue invoices")
    assert run.status == "awaiting_approval" and len(q.pending()) == 1 and env.outbox == []
    assert run.input_tokens == 150 and run.output_tokens == 30
    first = seen[0]
    assert first["auth"] == "Bearer secret" and first["body"]["stream"] is False
    assert first["body"]["messages"][0]["role"] == "system"
    assert {t["function"]["name"] for t in first["body"]["tools"]} >= {"list_invoices", "send_email"}
    # second call must carry the tool result back using Ollama's schema
    tool_msgs = [m for m in seen[1]["body"]["messages"] if m["role"] == "tool"]
    assert tool_msgs and tool_msgs[0]["tool_name"] == "list_invoices"
    assert any(m.get("tool_calls") for m in seen[1]["body"]["messages"])


def test_ollama_generator_and_abstain_contract():
    transport, seen = fake_ollama([{"role": "assistant", "content": "NO_ANSWER"}])
    svc = RAGService(generator=OllamaGenerator(host="http://fake", transport=transport), min_score=0.0)
    from pathlib import Path
    svc.ingest_directory(Path(__file__).resolve().parents[1] / "ragka" / "sample_docs")
    a = svc.answer("How long must passwords be?")
    assert a.abstained                                   # model said NO_ANSWER -> service abstains
    assert "ONLY the numbered sources" in seen[0]["body"]["messages"][0]["content"]


def test_web_console_is_served_and_usable():
    client = TestClient(create_app(llm=ScriptedLLM()))
    r = client.get("/")
    assert r.status_code == 200 and "approval console" in r.text.lower()
    assert "/approvals" in r.text and "/runs" in r.text

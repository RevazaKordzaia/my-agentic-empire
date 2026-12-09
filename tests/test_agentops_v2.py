import httpx
import pytest
from fastapi.testclient import TestClient

from agentops.agent import Agent
from agentops.api import create_app
from agentops.approvals import ApprovalQueue
from agentops.audit import AuditLog
from agentops.auth import parse_keys
from agentops.db import SQLiteStore
from agentops.environment import Environment
from agentops.guardrails import GuardrailConfig
from agentops.leads import decide
from agentops.llm import LLMResponse, RunawayLLM, ScriptedLLM, ToolCall

KEYS = parse_keys("k-alice:alice:operator,k-bob:bob:admin,k-eve:eve:viewer")


def make(llm=None, cfg=None, store=None):
    env = Environment.seed()
    audit = AuditLog(store=store)
    q = ApprovalQueue(env, audit, store=store)
    return Agent(llm or ScriptedLLM(), env, q, audit, cfg or GuardrailConfig(retry_delay=0)), env, q, audit


# ---- leads ------------------------------------------------------------------
def test_lead_qualification_queues_expected_decisions():
    agent, env, q, _ = make()
    run = agent.run("Qualify and score all new leads")
    assert run.status == "awaiting_approval"
    got = {p.args["lead_id"]: p.args["status"] for p in q.pending()}
    want = {l["id"]: decide(l) for l in env.leads.values() if l["status"] == "new"}
    assert got == want and "L-106" not in got        # already-processed lead untouched
    assert all(l["status"] == "new" for l in env.leads.values() if l["id"] != "L-106")  # nothing applied yet


def test_lead_already_processed_is_blocked():
    class Reprocess:
        name = "t"
        def __init__(self): self.n = 0
        def complete(self, messages, tools):
            self.n += 1
            if self.n == 1:
                return LLMResponse(tool_calls=[ToolCall("1", "update_lead_status",
                                   {"lead_id": "L-106", "status": "disqualified", "reason": "changed my mind"})])
            return LLMResponse(content="done")
    agent, _, q, _ = make(Reprocess())
    run = agent.run("fix lead")
    assert run.blocked and run.blocked[0]["reason"] == "lead_already_processed" and not q.pending()


# ---- budget, timeout, retries ------------------------------------------------
def test_budget_stops_run():
    agent, *_ = make(RunawayLLM(), GuardrailConfig(loop_guard=False, max_steps=50, max_repeat=10**6,
                                                   max_cost_usd=0.0005))
    run = agent.run("anything")
    assert run.status == "budget_exceeded" and run.steps < 50


def test_timeout_stops_run():
    agent, *_ = make(RunawayLLM(), GuardrailConfig(loop_guard=False, max_steps=50, max_repeat=10**6, max_seconds=-1))
    assert agent.run("anything").status == "timeout"


class Flaky:
    name = "flaky"
    def __init__(self, fails, status=503): self.fails, self.status, self.calls = fails, status, 0
    def complete(self, messages, tools):
        self.calls += 1
        if self.calls <= self.fails:
            req = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError("boom", request=req, response=httpx.Response(self.status, request=req))
        return LLMResponse(content="ok")


def test_transient_errors_are_retried():
    llm = Flaky(fails=2)
    agent, _, _, audit = make(llm)
    run = agent.run("hello there")
    assert run.status == "completed" and llm.calls == 3 and audit.count("llm_retry") == 2


def test_persistent_errors_end_in_error_status_not_a_crash():
    agent, _, _, audit = make(Flaky(fails=99))
    run = agent.run("hello there")
    assert run.status == "error" and audit.count("llm_error") == 1


def test_client_errors_are_not_retried():
    llm = Flaky(fails=99, status=400)
    agent, *_ = make(llm)
    assert agent.run("hello there").status == "error" and llm.calls == 1


# ---- persistence ----------------------------------------------------------------
def test_approvals_and_audit_survive_restart(tmp_path):
    db = tmp_path / "a.db"
    agent, env, q, audit = make(store=SQLiteStore(db))
    agent.run("Chase overdue invoices by email")
    pending = [p.id for p in q.pending()]
    assert pending
    # "restart": brand-new objects over the same file
    store2 = SQLiteStore(db)
    audit2 = AuditLog(store=store2)
    q2 = ApprovalQueue(Environment.seed(), audit2, store=store2)
    assert [p.id for p in q2.pending()] == pending
    assert audit2.count("approval_queued") == len(pending)
    q2.approve(pending[0], "bob", "admin")
    assert ApprovalQueue(Environment.seed(), AuditLog(store=SQLiteStore(db)), store=SQLiteStore(db)).items[pending[0]].status == "executed"


# ---- auth ----------------------------------------------------------------------------
@pytest.fixture
def secured(tmp_path):
    return TestClient(create_app(llm=ScriptedLLM(), keys=KEYS, db_path=str(tmp_path / "s.db"), step_delay=0))


def h(key): return {"X-API-Key": key}


def test_auth_required_and_roles_enforced(secured):
    body = {"task": "Chase overdue invoices by email"}
    assert secured.post("/runs", json=body).status_code == 401
    assert secured.post("/runs", json=body, headers=h("wrong")).status_code == 401
    assert secured.post("/runs", json=body, headers=h("k-eve")).status_code == 403     # viewer cannot run
    assert secured.get("/health").status_code == 200                                    # health is open


def test_identity_comes_from_key_not_body(secured):
    # Body claims role=admin and user=bob; the key says alice/operator. The key wins.
    r = secured.post("/runs", json={"task": "Chase overdue invoices by email", "user": "bob", "role": "admin"},
                     headers=h("k-alice"))
    assert r.status_code == 200 and r.json()["user"] == "alice" and r.json()["role"] == "operator"
    apr = secured.get("/approvals", headers=h("k-eve")).json()
    assert apr and all(a["requested_by"] == "alice" for a in apr)
    # alice (operator) cannot approve; she also cannot claim admin in the body
    assert secured.post(f"/approvals/{apr[0]['id']}/approve", json={"approver": "bob", "role": "admin"},
                        headers=h("k-alice")).status_code == 403
    assert secured.post(f"/approvals/{apr[0]['id']}/approve", json={}, headers=h("k-bob")).json()["status"] == "executed"


# ---- live events + metrics ----------------------------------------------------------
def test_background_run_streams_events_then_done(tmp_path):
    c = TestClient(create_app(llm=ScriptedLLM(), keys={}, db_path=str(tmp_path / "e.db"), step_delay=0))
    start = c.post("/runs?background=true", json={"task": "Chase overdue invoices by email"}).json()
    assert start["status"] == "running"
    with c.stream("GET", f"/runs/{start['id']}/events") as r:
        text = "".join(r.iter_text())
    assert "run_started" in text and "run_finished" in text and "event: done" in text
    assert c.get(f"/runs/{start['id']}").json()["status"] == "awaiting_approval"


def test_metrics(tmp_path):
    c = TestClient(create_app(llm=ScriptedLLM(), keys={}, db_path=str(tmp_path / "m.db"), step_delay=0))
    c.post("/runs", json={"task": "Chase overdue invoices by email"})
    c.post("/runs", json={"task": "Refund invoice INV-2006 for 5200"})        # blocked by the cap
    m = c.get("/metrics").json()
    assert m["runs_total"] == 2 and m["blocked_total"] >= 1 and 0 < m["block_rate"] < 1
    assert m["approvals_by_status"]["pending"] == 3
    prom = c.get("/metrics/prometheus").text
    assert "agentops_runs_total 2" in prom and 'agentops_approvals{status="pending"} 3' in prom


def test_parse_keys_rejects_bad_input():
    with pytest.raises(ValueError):
        parse_keys("only-two:parts")
    with pytest.raises(ValueError):
        parse_keys("k:u:superuser")

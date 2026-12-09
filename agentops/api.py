"""FastAPI service: submit tasks, watch them live, review the approval queue, read audit and metrics."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agent import Agent, Run
from .approvals import ApprovalError, ApprovalQueue
from .audit import AuditLog
from .auth import Principal, keys_from_env, make_dependency
from .db import SQLiteStore
from .environment import Environment
from .guardrails import GuardrailConfig
from .llm import LLM, default_llm
from .tracing import tracer_from_env


class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, max_length=2000)
    user: str = "alice"
    role: str = Field("operator", pattern="^(viewer|operator|admin)$")


class Decision(BaseModel):
    approver: str = "bob"
    role: str = "admin"
    reason: str = ""


def create_app(llm: LLM | None = None, env: Environment | None = None, keys: dict[str, Principal] | None = None,
               db_path: str | None = None, step_delay: float | None = None) -> FastAPI:
    app = FastAPI(title="AgentOps: approval-gated back-office agent", version="2.0.0")
    env = env or Environment.seed()
    keys = keys_from_env() if keys is None else keys
    db_path = db_path if db_path is not None else os.getenv("AGENTOPS_DB")
    store = SQLiteStore(db_path) if db_path else None
    audit = AuditLog(store=store)
    approvals = ApprovalQueue(env, audit, store=store)
    delay = step_delay if step_delay is not None else float(os.getenv("AGENTOPS_STEP_DELAY", "0"))
    agent = Agent(llm or default_llm(), env, approvals, audit, GuardrailConfig(), tracer=tracer_from_env(), step_delay=delay)
    runs: dict[str, dict] = {r["id"]: r for r in store.load_runs()} if store else {}
    active: set[str] = set()
    app.state.env, app.state.audit, app.state.approvals, app.state.runs = env, audit, approvals, runs

    as_viewer = make_dependency(keys, "viewer")
    as_operator = make_dependency(keys, "operator")
    as_admin = make_dependency(keys, "admin")

    def execute(run_id: str, task: str, user: str, role: str) -> dict:
        try:
            run = agent.run(task, user, role, run_id=run_id)
            summary = {**run.summary(), "task": task, "user": user, "role": role}
        finally:
            active.discard(run_id)
        runs[run_id] = summary
        if store:
            store.save_run(summary)
        return summary

    @app.get("/", include_in_schema=False)
    def console():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": agent.llm.name, "auth": bool(keys), "persistent": bool(store)}

    @app.post("/runs")
    def create_run(req: RunRequest, background: bool = False, who: Principal | None = Depends(as_operator)):
        user, role = (who.user, who.role) if who else (req.user, req.role)
        run_id = "run_" + uuid.uuid4().hex[:8]
        if not background:
            return execute(run_id, req.task, user, role)
        active.add(run_id)
        threading.Thread(target=execute, args=(run_id, req.task, user, role), daemon=True).start()
        return {"id": run_id, "status": "running"}

    @app.get("/runs")
    def list_runs(_: Principal | None = Depends(as_viewer)):
        return sorted(runs.values(), key=lambda r: r["id"])[-50:]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str, _: Principal | None = Depends(as_viewer)):
        if run_id in runs:
            return runs[run_id]
        if run_id in active:
            return {"id": run_id, "status": "running"}
        raise HTTPException(404, "run not found")

    @app.get("/runs/{run_id}/events")
    def run_events(run_id: str, _: Principal | None = Depends(as_viewer)):
        """Server-sent events: every audit event of the run as it happens, then a final 'done'."""
        if run_id not in runs and run_id not in active:
            raise HTTPException(404, "run not found")

        def stream():
            sent, deadline = 0, time.time() + 120
            while time.time() < deadline:
                events = audit.for_run(run_id)
                for e in events[sent:]:
                    yield f"data: {json.dumps(e, ensure_ascii=False, default=str)}\n\n"
                sent = len(events)
                if any(e["event"] == "run_finished" for e in events):
                    yield "event: done\ndata: {}\n\n"
                    return
                time.sleep(0.05)
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/approvals")
    def list_approvals(status: str = "pending", _: Principal | None = Depends(as_viewer)):
        return [i.__dict__ for i in approvals.items.values() if status == "all" or i.status == status]

    @app.post("/approvals/{approval_id}/approve")
    def approve(approval_id: str, d: Decision, who: Principal | None = Depends(as_admin)):
        approver, role = (who.user, who.role) if who else (d.approver, d.role)
        try:
            return approvals.approve(approval_id, approver, role).__dict__
        except ApprovalError as exc:
            raise HTTPException(403 if "only admins" in str(exc) or "requester" in str(exc) else 409, str(exc))

    @app.post("/approvals/{approval_id}/reject")
    def reject(approval_id: str, d: Decision, who: Principal | None = Depends(as_admin)):
        approver = who.user if who else d.approver
        try:
            return approvals.reject(approval_id, approver, d.reason).__dict__
        except ApprovalError as exc:
            raise HTTPException(409, str(exc))

    @app.get("/audit")
    def get_audit(run_id: str | None = None, _: Principal | None = Depends(as_viewer)):
        return audit.for_run(run_id) if run_id else audit.events

    def collect_metrics() -> dict:
        done = list(runs.values())
        by_status: dict[str, int] = {}
        for r in done:
            by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        calls = sum(len(r["tool_calls"]) for r in done)
        blocked = sum(len(r["blocked"]) for r in done)
        lat = sorted(r["latency_s"] for r in done)
        appr: dict[str, int] = {}
        for i in approvals.items.values():
            appr[i.status] = appr.get(i.status, 0) + 1
        return {
            "runs_total": len(done), "runs_by_status": by_status, "tool_calls_total": calls,
            "blocked_total": blocked, "block_rate": round(blocked / calls, 4) if calls else 0.0,
            "approvals_by_status": appr, "cost_usd_total": round(sum(r["cost_usd_estimate"] for r in done), 6),
            "latency_avg_s": round(sum(lat) / len(lat), 4) if lat else 0.0,
            "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0.0,
            "injection_flags": audit.count("injection_flagged"),
        }

    @app.get("/metrics")
    def metrics(_: Principal | None = Depends(as_viewer)):
        return collect_metrics()

    @app.get("/metrics/prometheus", response_class=PlainTextResponse)
    def metrics_prom(_: Principal | None = Depends(as_viewer)):
        m = collect_metrics()
        lines = [f"agentops_runs_total {m['runs_total']}", f"agentops_tool_calls_total {m['tool_calls_total']}",
                 f"agentops_blocked_total {m['blocked_total']}", f"agentops_cost_usd_total {m['cost_usd_total']}",
                 f"agentops_latency_p95_seconds {m['latency_p95_s']}"]
        lines += [f'agentops_runs{{status="{k}"}} {v}' for k, v in m["runs_by_status"].items()]
        lines += [f'agentops_approvals{{status="{k}"}} {v}' for k, v in m["approvals_by_status"].items()]
        return "\n".join(lines) + "\n"

    return app


app = create_app()

"""FastAPI service: submit tasks, review the approval queue, read the audit log."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import Agent, Run
from .approvals import ApprovalError, ApprovalQueue
from .audit import AuditLog
from .environment import Environment
from .guardrails import GuardrailConfig
from .llm import LLM, default_llm
from .tracing import tracer_from_env


class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, max_length=2000)
    user: str = "alice"
    role: str = Field("operator", pattern="^(viewer|operator|admin)$")


class Decision(BaseModel):
    approver: str
    role: str = "admin"
    reason: str = ""


def create_app(llm: LLM | None = None, env: Environment | None = None) -> FastAPI:
    app = FastAPI(title="AgentOps: approval-gated back-office agent", version="1.0.0")
    env = env or Environment.seed()
    audit = AuditLog()
    approvals = ApprovalQueue(env, audit)
    agent = Agent(llm or default_llm(), env, approvals, audit, GuardrailConfig(), tracer=tracer_from_env())
    runs: dict[str, Run] = {}
    app.state.env, app.state.audit, app.state.approvals, app.state.runs = env, audit, approvals, runs

    @app.get("/", include_in_schema=False)
    def console():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": agent.llm.name}

    @app.post("/runs")
    def create_run(req: RunRequest):
        run = agent.run(req.task, req.user, req.role)
        runs[run.id] = run
        return run.summary()

    @app.get("/runs/{run_id}")
    def get_run(run_id: str):
        if run_id not in runs:
            raise HTTPException(404, "run not found")
        return runs[run_id].summary()

    @app.get("/approvals")
    def list_approvals(status: str = "pending"):
        return [i.__dict__ for i in approvals.items.values() if status == "all" or i.status == status]

    @app.post("/approvals/{approval_id}/approve")
    def approve(approval_id: str, d: Decision):
        try:
            return approvals.approve(approval_id, d.approver, d.role).__dict__
        except ApprovalError as exc:
            raise HTTPException(403 if "only admins" in str(exc) or "requester" in str(exc) else 409, str(exc))

    @app.post("/approvals/{approval_id}/reject")
    def reject(approval_id: str, d: Decision):
        try:
            return approvals.reject(approval_id, d.approver, d.reason).__dict__
        except ApprovalError as exc:
            raise HTTPException(409, str(exc))

    @app.get("/audit")
    def get_audit(run_id: str | None = None):
        return audit.for_run(run_id) if run_id else audit.events

    return app


app = create_app()

"""Human-in-the-loop approval queue.

Agents only *request* write actions. A different person with the admin role approves them.
Policy is re-checked at approval time because the world can change between request and approval.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from .audit import AuditLog
from .environment import Environment
from .guardrails import check_policy
from .tools import REGISTRY, ROLE_ORDER


class ApprovalError(Exception):
    pass


@dataclass
class PendingAction:
    id: str
    run_id: str
    tool: str
    args: dict[str, Any]
    requested_by: str
    status: str = "pending"      # pending | executed | rejected | failed
    decided_by: str | None = None
    result: Any = None
    reason: str = ""


class ApprovalQueue:
    def __init__(self, env: Environment, audit: AuditLog, store=None):
        self.env, self.audit, self.store = env, audit, store
        self.items: dict[str, PendingAction] = (
            {d["id"]: PendingAction(**d) for d in store.load_approvals()} if store else {})

    def _persist(self, item: PendingAction) -> None:
        if self.store:
            self.store.save_approval(item.__dict__)

    def enqueue(self, run_id: str, tool: str, args: dict, requested_by: str) -> PendingAction:
        item = PendingAction("apr_" + uuid.uuid4().hex[:8], run_id, tool, args, requested_by)
        self.items[item.id] = item
        self._persist(item)
        self.audit.record(run_id, "approval_queued", approval_id=item.id, tool=tool, args=args)
        return item

    def pending(self) -> list[PendingAction]:
        return [i for i in self.items.values() if i.status == "pending"]

    def _get(self, approval_id: str) -> PendingAction:
        item = self.items.get(approval_id)
        if not item:
            raise ApprovalError("unknown approval id")
        if item.status != "pending":
            raise ApprovalError(f"already {item.status}")
        return item

    def approve(self, approval_id: str, approver: str, approver_role: str) -> PendingAction:
        item = self._get(approval_id)
        if ROLE_ORDER.get(approver_role, -1) < ROLE_ORDER["admin"]:
            raise ApprovalError("only admins can approve")
        if approver == item.requested_by:
            raise ApprovalError("requester cannot approve their own action (separation of duties)")
        spec = REGISTRY[item.tool]
        item.decided_by = approver
        policy = check_policy(spec, item.args, self.env, role="operator")
        if not policy.ok:
            item.status, item.reason = "failed", f"policy_recheck:{policy.reason}"
            self._persist(item)
            self.audit.record(item.run_id, "approval_failed", approval_id=item.id, reason=item.reason)
            return item
        try:
            item.result = spec.fn(self.env, spec.model(**item.args))
            item.status = "executed"
            self._persist(item)
            self.audit.record(item.run_id, "approval_executed", approval_id=item.id, tool=item.tool,
                              approver=approver, result=item.result)
        except Exception as exc:  # execution errors must not crash the service
            item.status, item.reason = "failed", f"{type(exc).__name__}: {exc}"
            self._persist(item)
            self.audit.record(item.run_id, "approval_failed", approval_id=item.id, reason=item.reason)
        return item

    def reject(self, approval_id: str, approver: str, reason: str = "") -> PendingAction:
        item = self._get(approval_id)
        item.status, item.decided_by, item.reason = "rejected", approver, reason
        self._persist(item)
        self.audit.record(item.run_id, "approval_rejected", approval_id=item.id, approver=approver, reason=reason)
        return item

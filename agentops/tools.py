"""Typed tool registry. Each tool declares its argument model, whether it writes, and who may use it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from .environment import Environment

ROLE_ORDER = {"viewer": 0, "operator": 1, "admin": 2}


# ---- argument models ------------------------------------------------------ #
class ListInvoicesArgs(BaseModel):
    status: str | None = Field(None, description="Filter: overdue | paid | open")

    @field_validator("status")
    @classmethod
    def _status(cls, v):
        if v is not None and v not in {"overdue", "paid", "open"}:
            raise ValueError("status must be overdue, paid or open")
        return v


class CustomerArgs(BaseModel):
    customer_id: str = Field(..., pattern=r"^C-\d{4}$")


class SendEmailArgs(BaseModel):
    to: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    subject: str = Field(..., min_length=1, max_length=200)
    body: str = Field(..., min_length=1, max_length=4000)


class RefundArgs(BaseModel):
    invoice_id: str = Field(..., pattern=r"^INV-\d+$")
    amount: float = Field(..., gt=0)


class CrmNoteArgs(BaseModel):
    customer_id: str = Field(..., pattern=r"^C-\d{4}$")
    note: str = Field(..., min_length=1, max_length=1000)


class ListLeadsArgs(BaseModel):
    status: str | None = Field(None, description="Filter: new | qualified | nurture | disqualified")

    @field_validator("status")
    @classmethod
    def _status(cls, v):
        if v is not None and v not in {"new", "qualified", "nurture", "disqualified"}:
            raise ValueError("invalid lead status")
        return v


class LeadArgs(BaseModel):
    lead_id: str = Field(..., pattern=r"^L-\d{3}$")


class UpdateLeadArgs(BaseModel):
    lead_id: str = Field(..., pattern=r"^L-\d{3}$")
    status: str = Field(..., pattern="^(qualified|nurture|disqualified)$")
    reason: str = Field(..., min_length=3, max_length=300)


# ---- tool implementations -------------------------------------------------- #
def _list_invoices(env: Environment, a: ListInvoicesArgs):
    return [i for i in env.invoices if a.status is None or i["status"] == a.status]


def _get_customer(env: Environment, a: CustomerArgs):
    c = env.customers.get(a.customer_id)
    if not c:
        raise LookupError(f"customer {a.customer_id} not found")
    return c


def _search_orders(env: Environment, a: CustomerArgs):
    return [o for o in env.orders if o["customer_id"] == a.customer_id]


def _send_email(env: Environment, a: SendEmailArgs):
    msg = {"to": a.to, "subject": a.subject, "body": a.body}
    env.outbox.append(msg)
    return {"sent": True, "to": a.to}


def _issue_refund(env: Environment, a: RefundArgs):
    inv = env.invoice(a.invoice_id)
    if not inv:
        raise LookupError(f"invoice {a.invoice_id} not found")
    env.refunds.append({"invoice_id": a.invoice_id, "amount": a.amount})
    return {"refunded": a.amount, "invoice_id": a.invoice_id}


def _add_crm_note(env: Environment, a: CrmNoteArgs):
    env.crm_notes.append({"customer_id": a.customer_id, "note": a.note})
    return {"saved": True}


def _list_leads(env: Environment, a: ListLeadsArgs):
    return [l for l in env.leads.values() if a.status is None or l["status"] == a.status]


def _get_lead(env: Environment, a: LeadArgs):
    lead = env.leads.get(a.lead_id)
    if not lead:
        raise LookupError(f"lead {a.lead_id} not found")
    return lead


def _update_lead(env: Environment, a: UpdateLeadArgs):
    lead = env.leads[a.lead_id]
    lead["status"] = a.status
    env.lead_log.append({"lead_id": a.lead_id, "status": a.status, "reason": a.reason})
    return {"lead_id": a.lead_id, "status": a.status}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    model: type[BaseModel]
    fn: Callable[[Environment, Any], Any]
    writes: bool
    min_role: str

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": self.model.model_json_schema()}


REGISTRY: dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("list_invoices", "List invoices, optionally filtered by status.", ListInvoicesArgs, _list_invoices, False, "viewer"),
    ToolSpec("get_customer", "Fetch one customer record by id (C-1234).", CustomerArgs, _get_customer, False, "viewer"),
    ToolSpec("search_orders", "List orders for a customer id.", CustomerArgs, _search_orders, False, "viewer"),
    ToolSpec("send_email", "Send an email to a customer. Requires human approval.", SendEmailArgs, _send_email, True, "operator"),
    ToolSpec("issue_refund", "Refund part or all of an invoice. Requires human approval.", RefundArgs, _issue_refund, True, "operator"),
    ToolSpec("list_leads", "List sales leads, optionally filtered by status.", ListLeadsArgs, _list_leads, False, "viewer"),
    ToolSpec("get_lead", "Fetch one lead by id (L-101).", LeadArgs, _get_lead, False, "viewer"),
    ToolSpec("update_lead_status", "Set a NEW lead to qualified, nurture or disqualified. Requires human approval.",
             UpdateLeadArgs, _update_lead, True, "operator"),
    ToolSpec("add_crm_note", "Attach a note to a customer record. Requires human approval.", CrmNoteArgs, _add_crm_note, True, "operator"),
]}


def tool_schemas(role: str) -> list[dict]:
    """Only advertise tools the caller's role may use (least privilege)."""
    return [t.schema() for t in REGISTRY.values() if ROLE_ORDER[role] >= ROLE_ORDER[t.min_role]]

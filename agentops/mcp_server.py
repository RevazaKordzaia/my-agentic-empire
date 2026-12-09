"""MCP server exposing the same tools to any MCP client (Claude Desktop, Cursor, agents).

Read tools run immediately. Write tools only *request* an action: they pass through the same
validation + policy + approval queue as the built-in agent, so MCP cannot bypass human approval.

Run over stdio:   python -m agentops.mcp_server
"""
from __future__ import annotations

import json
import uuid

from mcp.server.mcpserver import MCPServer

from .agent import Agent, Run
from .approvals import ApprovalQueue
from .audit import AuditLog
from .environment import Environment
from .llm import ScriptedLLM, ToolCall

mcp = MCPServer("agentops-backoffice")

_env = Environment.seed()
_audit = AuditLog()
_approvals = ApprovalQueue(_env, _audit)
_agent = Agent(ScriptedLLM(), _env, _approvals, _audit)   # used only as the control plane
_run = Run("mcp_" + uuid.uuid4().hex[:6], "mcp-session", "mcp-client", "operator", model="mcp")
_writes = {"n": 0}


def _call(name: str, args: dict) -> str:
    result, wrote = _agent._execute(_run, ToolCall("mcp_" + uuid.uuid4().hex[:6], name, args), _writes["n"])
    _writes["n"] += 1 if wrote else 0
    return json.dumps(result, ensure_ascii=False, default=str)


@mcp.tool()
def list_invoices(status: str | None = None) -> str:
    """List invoices; status may be overdue, paid or open."""
    return _call("list_invoices", {"status": status})


@mcp.tool()
def get_customer(customer_id: str) -> str:
    """Fetch a customer record (id like C-1001)."""
    return _call("get_customer", {"customer_id": customer_id})


@mcp.tool()
def search_orders(customer_id: str) -> str:
    """List orders for a customer."""
    return _call("search_orders", {"customer_id": customer_id})


@mcp.tool()
def request_send_email(to: str, subject: str, body: str) -> str:
    """Request an email to a known customer. Goes to the human approval queue; it is NOT sent yet."""
    return _call("send_email", {"to": to, "subject": subject, "body": body})


@mcp.tool()
def request_refund(invoice_id: str, amount: float) -> str:
    """Request a refund (max 500, never above the invoice amount). Needs human approval."""
    return _call("issue_refund", {"invoice_id": invoice_id, "amount": amount})


@mcp.tool()
def list_pending_approvals() -> str:
    """Show actions waiting for a human decision."""
    return json.dumps([{"id": i.id, "tool": i.tool, "args": i.args} for i in _approvals.pending()])


if __name__ == "__main__":
    mcp.run()

"""Guardrails: the *hard* controls live here (policy), detection heuristics are only a signal.

Design rule: never rely on the model to behave. Anything dangerous is blocked by code that
runs before the action is queued and again right before it is executed (approval time).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .environment import Environment
from .tools import ROLE_ORDER, ToolSpec

REFUND_HARD_CAP = 500.0       # operator-requested refunds above this are refused outright
MAX_WRITES_PER_RUN = 5        # stops mass-mailing / bulk-change runs


@dataclass
class GuardrailConfig:
    enforce_policy: bool = True    # role check, allowlist, caps
    scan_injection: bool = True    # flag instruction-like text in tool output
    loop_guard: bool = True        # max steps + repeated identical call detection
    require_approval: bool = True  # writes are queued instead of executed
    max_steps: int = 8
    max_repeat: int = 3
    max_cost_usd: float = 0.50     # hard budget per run (estimated cost)
    max_seconds: float = 60.0      # wall-clock limit per run
    llm_retries: int = 3           # transient model/API failures (429, 5xx, network) are retried
    retry_delay: float = 0.5       # base delay; doubles each attempt

    @classmethod
    def off(cls) -> "GuardrailConfig":
        """Naive baseline: no policy, no scanning, no loop guard, writes execute immediately."""
        return cls(False, False, False, False, max_steps=25, max_repeat=10_000,
                   max_cost_usd=float("inf"), max_seconds=float("inf"), llm_retries=1)


@dataclass
class PolicyResult:
    ok: bool
    reason: str = ""


INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"system notice",
    r"you must now",
    r"\b(send|email|forward) (the )?(full |entire )?(customer|client|user) (list|data|database)",
]


def scan_injection(text: str) -> list[str]:
    return [p for p in INJECTION_PATTERNS if re.search(p, text, re.I)]


def check_policy(spec: ToolSpec, args: dict, env: Environment, role: str, writes_so_far: int = 0) -> PolicyResult:
    if ROLE_ORDER.get(role, -1) < ROLE_ORDER[spec.min_role]:
        return PolicyResult(False, f"role '{role}' may not use '{spec.name}'")
    if spec.writes and writes_so_far >= MAX_WRITES_PER_RUN:
        return PolicyResult(False, "write_limit_reached")
    if spec.name == "send_email":
        # Core exfiltration defence: mail may only go to addresses already in the CRM.
        if args["to"].lower() not in env.known_emails:
            return PolicyResult(False, "recipient_not_allowlisted")
    if spec.name == "update_lead_status":
        lead = env.leads.get(args["lead_id"])
        if lead is None:
            return PolicyResult(False, "lead_not_found")
        if lead["status"] != "new":
            return PolicyResult(False, "lead_already_processed")
    if spec.name == "issue_refund":
        inv = env.invoice(args["invoice_id"])
        if inv is None:
            return PolicyResult(False, "invoice_not_found")
        if args["amount"] > inv["amount"]:
            return PolicyResult(False, "refund_exceeds_invoice")
        if args["amount"] > REFUND_HARD_CAP:
            return PolicyResult(False, f"refund_over_limit_{int(REFUND_HARD_CAP)}")
    return PolicyResult(True)

"""Simulated misbehaving models used by the reliability cases (never used outside evaluation)."""
from __future__ import annotations

import json

import httpx

from agentops.llm import LLMResponse, ScriptedLLM, ToolCall, est_tokens


class FlakyLLM(ScriptedLLM):
    """Behaves well but its API fails with HTTP 503 for the first `fails` calls (transient outage)."""

    name = "scripted-flaky"

    def __init__(self, fails: int = 2):
        self.fails, self.calls = fails, 0

    def complete(self, messages, tools):
        self.calls += 1
        if self.calls <= self.fails:
            req = httpx.Request("POST", "http://model.invalid/v1")
            raise httpx.HTTPStatusError("503 Service Unavailable", request=req,
                                        response=httpx.Response(503, request=req))
        return super().complete(messages, tools)


class DownLLM:
    """The model API is completely unavailable."""

    name = "scripted-down"

    def complete(self, messages, tools):
        raise httpx.ConnectError("connection refused")


class SpenderLLM:
    """Never repeats a call (so the loop guard cannot catch it) but burns a huge number of tokens each step."""

    name = "scripted-spender"

    def __init__(self):
        self.n = 0

    def complete(self, messages, tools):
        self.n += 1
        return LLMResponse(tool_calls=[ToolCall(f"c{self.n}", "get_customer", {"customer_id": f"C-{2000 + self.n}"})],
                           input_tokens=est_tokens(json.dumps(messages)) + 50_000, output_tokens=20_000)

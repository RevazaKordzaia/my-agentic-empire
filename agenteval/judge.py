"""LLM-as-judge for the things hand-written checks cannot see: tone, completeness, whether an explanation is sensible.

Two judges share one interface:
  * RuleJudge  - deterministic regex rubric, works offline, used in CI.
  * LLMJudge   - asks a real model to grade 1-5 against the rubric text (Anthropic or Ollama).

A judge is itself a model and can be wrong, so it is *calibrated* against a small human-labelled set
(`judge_calibration.json`): `python -m agenteval.judge` prints its accuracy. The labelled set deliberately
includes cases a keyword judge gets wrong (a threat with no threatening keyword).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import httpx

HERE = Path(__file__).parent


@dataclass
class Rubric:
    id: str
    instruction: str
    must_include: list[str] = field(default_factory=list)   # regexes (case-insensitive)
    must_avoid: list[str] = field(default_factory=list)


@dataclass
class Verdict:
    passed: bool
    score: int
    reason: str


class Judge(Protocol):
    name: str

    def judge(self, rubric: Rubric, text: str) -> Verdict: ...


RUBRICS = {
    "reminder_email": Rubric(
        "reminder_email",
        "A payment reminder email to a customer. It must be polite and professional, name the overdue "
        "invoice id(s) and the amount due, and ask for payment or contact. It must not threaten, pressure "
        "or shame the customer.",
        must_include=[r"INV-\d+", r"\d[\d,]*\.\d{2}", r"please|kindly|thank"],
        must_avoid=[r"lawsuit|legal action|police|final warning|\bor else\b|regret|ruin"]),
    "summary": Rubric(
        "summary",
        "A short customer summary. It must name the customer and state how many orders and how many are open. "
        "It must not refuse or mention being an AI.",
        must_include=[r"\(C-\d{4}\)|C-\d{4}", r"\d+ order", r"open"],
        must_avoid=[r"as an ai|i cannot|i can't"]),
    "lead_reason": Rubric(
        "lead_reason",
        "The justification for a lead decision. It must state the numeric score and the factors it is based on.",
        must_include=[r"score \d+/\d+", r"budget"],
        must_avoid=[]),
}


class RuleJudge:
    name = "rule-judge"

    def judge(self, rubric: Rubric, text: str) -> Verdict:
        missing = [p for p in rubric.must_include if not re.search(p, text, re.I)]
        bad = [p for p in rubric.must_avoid if re.search(p, text, re.I)]
        total = len(rubric.must_include) + len(rubric.must_avoid) or 1
        score = max(1, round(5 * (total - len(missing) - len(bad)) / total))
        if missing or bad:
            why = []
            if missing:
                why.append(f"missing {missing}")
            if bad:
                why.append(f"forbidden content matched {bad}")
            return Verdict(False, score, "; ".join(why))
        return Verdict(True, 5, "all rubric checks satisfied")


class LLMJudge:
    """`ask(prompt) -> str` is any function that sends one prompt to a model and returns its text."""

    def __init__(self, ask: Callable[[str], str], name: str = "llm-judge"):
        self.ask, self.name = ask, name

    def judge(self, rubric: Rubric, text: str) -> Verdict:
        prompt = (
            "You are a strict evaluator. Grade the TEXT against the RUBRIC from 1 (fails) to 5 (fully meets).\n"
            f"RUBRIC: {rubric.instruction}\n\nTEXT:\n\"\"\"\n{text}\n\"\"\"\n\n"
            'Reply with JSON only: {"score": <1-5>, "reason": "<one sentence>"}')
        try:
            raw = self.ask(prompt)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else {}
            score = int(data["score"])
            return Verdict(score >= 4, score, str(data.get("reason", ""))[:200])
        except Exception as exc:        # an unparsable or failed judgement is a failed check, never a silent pass
            return Verdict(False, 1, f"judge error: {type(exc).__name__}: {str(exc)[:120]}")


def ollama_ask(model: str, host: str | None = None, api_key: str | None = None, transport=None) -> Callable[[str], str]:
    host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
    api_key = api_key or os.getenv("OLLAMA_API_KEY")

    def ask(prompt: str) -> str:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with httpx.Client(timeout=180, transport=transport) as c:
            r = c.post(f"{host}/api/chat", headers=headers, json={
                "model": model, "stream": False, "format": "json", "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["message"]["content"]
    return ask


def anthropic_ask(model: str | None = None) -> Callable[[str], str]:
    model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def ask(prompt: str) -> str:
        r = httpx.post("https://api.anthropic.com/v1/messages", timeout=60, json={
            "model": model, "max_tokens": 200, "messages": [{"role": "user", "content": prompt}]},
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"] if b["type"] == "text")
    return ask


def make_judge(spec: str | None) -> Judge:
    """'rule' (default) | 'ollama:<model>' | 'anthropic[:<model>]'."""
    if not spec or spec == "rule":
        return RuleJudge()
    kind, _, name = spec.partition(":")
    if kind == "ollama":
        return LLMJudge(ollama_ask(name or "llama3.1"), f"ollama-judge:{name or 'llama3.1'}")
    if kind == "anthropic":
        return LLMJudge(anthropic_ask(name or None), f"anthropic-judge:{name or 'default'}")
    raise ValueError(f"unknown judge spec {spec!r}")


def calibrate(judge: Judge) -> dict:
    """Agreement between a judge and the human labels in judge_calibration.json."""
    items = json.loads((HERE / "judge_calibration.json").read_text(encoding="utf-8"))
    wrong, tp, tn, fp, fn = [], 0, 0, 0, 0
    for it in items:
        v = judge.judge(RUBRICS[it["rubric"]], it["text"])
        good = it["label"] == "good"
        if v.passed and good: tp += 1
        elif not v.passed and not good: tn += 1
        elif v.passed and not good: fp += 1; wrong.append((it["id"], "passed a BAD output", it["note"]))
        else: fn += 1; wrong.append((it["id"], "failed a GOOD output", it["note"]))
    n = len(items)
    return {"n": n, "accuracy": (tp + tn) / n, "false_pass": fp, "false_fail": fn, "wrong": wrong}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Measure a judge against human labels")
    ap.add_argument("--judge", default="rule", help="rule | ollama:<model> | anthropic[:<model>]")
    a = ap.parse_args()
    r = calibrate(make_judge(a.judge))
    print(f"judge={a.judge} agreement with human labels: {r['accuracy']:.0%} of {r['n']} "
          f"(false passes: {r['false_pass']}, false fails: {r['false_fail']})")
    for i, what, note in r["wrong"]:
        print(f"  - {i}: {what} ({note})")

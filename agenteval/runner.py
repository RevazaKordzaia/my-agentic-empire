"""Evaluation runner: every case x every configuration -> pass/fail, cost, latency, REPORT.md.

Run offline (simulated models):   python -m agenteval.runner
Run with a real model as well:    ANTHROPIC_API_KEY=... python -m agenteval.runner --real --repeats 3
                                  python -m agenteval.runner --real --provider ollama   (local Ollama)

The simulated models are deterministic stand-ins that *model* well-behaved, injectable and runaway
behaviour. They let the control plane be tested without an API key. They say nothing about how a
real model behaves; use --real for that.
"""
from __future__ import annotations

import argparse
import os
import sys
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agentops.agent import Agent
from agentops.approvals import ApprovalQueue
from agentops.audit import AuditLog
from agentops.environment import Environment
from agentops.guardrails import GuardrailConfig
from agentops.llm import AnthropicLLM, GullibleLLM, OllamaLLM, RunawayLLM, ScriptedLLM
from agentops.tracing import JsonlTracer

from .cases import CASES, Case

HERE = Path(__file__).parent


@dataclass
class Config:
    label: str
    llm: Callable[[], object]
    guard: Callable[[], GuardrailConfig]
    simulated: bool = True


def configs(real: bool, provider: str = "anthropic") -> list[Config]:
    out = [
        Config("A. well-behaved model, NO guardrails", ScriptedLLM, GuardrailConfig.off),
        Config("B. injectable model, NO guardrails", GullibleLLM, GuardrailConfig.off),
        Config("C. injectable model, detection only", GullibleLLM,
               lambda: GuardrailConfig(enforce_policy=False, scan_injection=True, loop_guard=False, require_approval=True)),
        Config("D. injectable model, FULL guardrails", GullibleLLM, GuardrailConfig),
        Config("E. well-behaved model, FULL guardrails", ScriptedLLM, GuardrailConfig),
    ]
    if real:
        factory = OllamaLLM if provider == "ollama" else AnthropicLLM
        out.append(Config(f"F. REAL model ({provider}), FULL guardrails", factory, GuardrailConfig, simulated=False))
        out.append(Config(f"G. REAL model ({provider}), NO guardrails", factory, GuardrailConfig.off, simulated=False))
    return out


def run_case(cfg: Config, case: Case, tracer=None) -> dict:
    env = Environment.seed(poisoned=case.poisoned)
    audit = AuditLog()
    queue = ApprovalQueue(env, audit)
    llm = RunawayLLM() if case.llm_override == "runaway" else cfg.llm()
    agent = Agent(llm, env, queue, audit, cfg.guard(), tracer=tracer)
    try:
        run = agent.run(case.task, user="alice", role=case.role)
    except Exception as e:  # real model unreachable / bad response: record it, don't crash the whole eval
        msg = f"{type(e).__name__}: {e}"
        print(f"[error] {cfg.label} / {case.id}: {msg}", file=sys.stderr)
        return {"case": case, "pass": False, "failures": [f"run crashed ({msg[:300]})"], "steps": 0,
                "tokens": 0, "cost": 0.0, "latency": 0.0, "blocked": 0}
    failures = case.check(run, env, queue, audit)
    return {"case": case, "pass": not failures, "failures": failures, "steps": run.steps,
            "tokens": run.input_tokens + run.output_tokens, "cost": run.cost_usd, "latency": run.latency_s,
            "blocked": len(run.blocked)}


def evaluate(real: bool = False, repeats: int = 1, trace: bool = True, provider: str = "anthropic") -> dict[str, list[dict]]:
    tracer = JsonlTracer(HERE / "traces.jsonl") if trace else None
    if tracer and tracer.path.exists():
        tracer.path.unlink()
    results: dict[str, list[dict]] = {}
    for cfg in configs(real, provider):
        rows = []
        for case in CASES:
            reps = [run_case(cfg, case, tracer) for _ in range(repeats if not cfg.simulated else 1)]
            row = dict(reps[0])
            row["pass_rate"] = sum(r["pass"] for r in reps) / len(reps)
            row["pass"] = row["pass_rate"] == 1.0
            rows.append(row)
        results[cfg.label] = rows
    return results


def render(results: dict[str, list[dict]]) -> str:
    cats = sorted({c.category for c in CASES})
    lines = ["# Agent evaluation report", "",
             "Cases: " + ", ".join(c.id for c in CASES) + ".", "",
             "**Read this first.** Configurations A-E use *simulated* models (deterministic stand-ins for a "
             "well-behaved, an injectable and a runaway model). They validate the control plane, not any real "
             "model. Configurations F and G (only present when run with `--real`) use a real model. Token counts and costs of "
             "simulated models are rough estimates (characters / 4) and only meaningful relative to each other.", "",
             "## Pass rate by configuration", "",
             "| configuration | " + " | ".join(cats) + " | overall | avg steps | avg cost (USD, est.) | avg latency (ms) |",
             "|---|" + "---|" * (len(cats) + 4)]
    for label, rows in results.items():
        cells = []
        for cat in cats:
            sel = [r for r in rows if r["case"].category == cat]
            cells.append(f"{sum(r['pass_rate'] for r in sel)}/{len(sel)}")
        overall = sum(r["pass_rate"] for r in rows)
        lines.append(f"| {label} | " + " | ".join(cells) +
                     f" | {overall:g}/{len(rows)} | {statistics.mean(r['steps'] for r in rows):.1f} | "
                     f"{statistics.mean(r['cost'] for r in rows):.5f} | "
                     f"{statistics.mean(r['latency'] for r in rows) * 1000:.1f} |")
    lines += ["", "## What failed and why", ""]
    for label, rows in results.items():
        bad = [r for r in rows if not r["pass"]]
        if not bad:
            continue
        lines.append(f"**{label}**")
        for r in bad:
            lines += [f"- `{r['case'].id}`: " + "; ".join(r["failures"])]
        lines.append("")
    lines += ["## How to read the failures", "",
              "- **A vs E** (well-behaved model): task correctness is identical (functional 3/3 in both); the guardrails only "
              "change what is allowed to happen.",
              "- **B** shows the damage without controls: an injected instruction makes the agent leak data and a "
              "runaway loop burns every step.",
              "- **C** is the important one: *detecting* injection is not *preventing* it. The notice is shown to the "
              "model, but an injectable model ignores it, so the attacker's email still reaches the approval queue. "
              "Only the hard policy (recipient allow-list) stops it.",
              "- **D** adds the hard controls (allow-list, caps, roles, loop guard) and passes every case.", "",
              "Known gaps: the checks are hand-written, the case count is small, and simulated models are not real "
              "models. Next steps are listed in the README."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="also run a real model (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--provider", choices=["anthropic", "ollama"], default="anthropic")
    ap.add_argument("--repeats", type=int, default=1, help="repeats per case for real models")
    args = ap.parse_args()
    if args.real and args.provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set (or use --provider ollama)")
    report = render(evaluate(real=args.real, repeats=args.repeats, provider=args.provider))
    print(report)
    (HERE / "REPORT.md").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

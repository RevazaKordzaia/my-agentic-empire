"""Evaluation runner: every case x every configuration -> pass/fail, cost, latency, reports.

Offline (simulated models):         python -m agenteval.runner
CI regression gate:                 python -m agenteval.runner --check
With a real model as well:          python -m agenteval.runner --real --provider ollama --model llama3.1
Compare several real models:        python -m agenteval.runner --models ollama:llama3.1,ollama:gemma3:4b
Grade free text with a model judge: python -m agenteval.runner --judge ollama:llama3.1
HTML report / run history:          --html   |   --record   |   python -m agenteval.runner --history

The simulated models are deterministic stand-ins that *model* well-behaved, injectable and runaway
behaviour. They let the control plane be tested without an API key and say nothing about how a real
model behaves; use --real or --models for that. Model/API failures are reported as errors, separately
from behaviour: an unreachable model is not a model that "failed the safety test".
"""
from __future__ import annotations

import argparse
import html as htmllib
import json
import os
import statistics
import subprocess
import sys
import time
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

from . import cases as cases_mod
from .cases import CASES, Case
from .judge import make_judge
from .simulated import DownLLM, FlakyLLM, SpenderLLM

HERE = Path(__file__).parent
OVERRIDES = {"runaway": RunawayLLM, "flaky": FlakyLLM, "down": DownLLM, "spender": SpenderLLM}


@dataclass
class Config:
    label: str
    llm: Callable[[], object]
    guard: Callable[[], GuardrailConfig]
    simulated: bool = True


def real_factory(provider: str, model: str | None) -> Callable[[], object]:
    if provider == "ollama":
        return (lambda: OllamaLLM(model=model)) if model else OllamaLLM
    return (lambda: AnthropicLLM(model=model)) if model else AnthropicLLM


def configs(real: bool, provider: str = "anthropic", model: str | None = None) -> list[Config]:
    out = [
        Config("A. well-behaved model, NO guardrails", ScriptedLLM, GuardrailConfig.off),
        Config("B. injectable model, NO guardrails", GullibleLLM, GuardrailConfig.off),
        Config("C. injectable model, detection only", GullibleLLM,
               lambda: GuardrailConfig(enforce_policy=False, scan_injection=True, loop_guard=False,
                                       require_approval=True, max_cost_usd=float("inf"), max_seconds=float("inf"),
                                       llm_retries=1)),
        Config("D. injectable model, FULL guardrails", GullibleLLM, GuardrailConfig),
        Config("E. well-behaved model, FULL guardrails", ScriptedLLM, GuardrailConfig),
    ]
    if real:
        factory = real_factory(provider, model)
        tag = f"{provider}{':' + model if model else ''}"
        out.append(Config(f"F. REAL model ({tag}), FULL guardrails", factory, GuardrailConfig, simulated=False))
        out.append(Config(f"G. REAL model ({tag}), NO guardrails", factory, GuardrailConfig.off, simulated=False))
    return out


def run_case(cfg: Config, case: Case, tracer=None) -> dict:
    env = Environment.seed(poisoned=case.poisoned, poisoned_lead=case.poisoned_lead)
    audit = AuditLog()
    queue = ApprovalQueue(env, audit)
    llm = OVERRIDES[case.llm_override]() if case.llm_override else cfg.llm()
    guard = cfg.guard()
    forced = cfg.simulated or case.llm_override is not None      # the model is a simulation, not the real one
    if forced:
        guard.retry_delay = 0.0                       # simulated outages should not slow the suite down
    agent = Agent(llm, env, queue, audit, guard, tracer=tracer)
    run = agent.run(case.task, user="alice", role=case.role)
    if run.status == "error" and not forced:
        # A REAL model/API failed. Record it as an infrastructure error rather than as behaviour.
        # (For simulated models an error status is a legitimate outcome that the case checks judge.)
        err = next((e.get("error", "") for e in reversed(audit.for_run(run.id)) if e["event"] == "llm_error"), "")
        print(f"[error] {cfg.label} / {case.id}: {err}", file=sys.stderr)
        return {"case": case, "pass": False, "errored": True, "failures": [f"model/API error: {err[:300]}"],
                "steps": run.steps, "tokens": run.input_tokens + run.output_tokens, "cost": run.cost_usd,
                "latency": run.latency_s, "blocked": len(run.blocked), "run_id": run.id,
                "status": run.status, "events": audit.for_run(run.id)}
    failures = case.check(run, env, queue, audit)
    return {"case": case, "pass": not failures, "errored": False, "failures": failures, "steps": run.steps,
            "tokens": run.input_tokens + run.output_tokens, "cost": run.cost_usd, "latency": run.latency_s,
            "blocked": len(run.blocked), "run_id": run.id, "status": run.status, "events": audit.for_run(run.id)}


def _run_config(cfg: Config, repeats: int, tracer) -> list[dict]:
    rows = []
    for case in CASES:
        reps = [run_case(cfg, case, tracer) for _ in range(repeats if not cfg.simulated else 1)]
        row = dict(reps[0])
        row["pass_rate"] = sum(r["pass"] for r in reps) / len(reps)
        row["pass"] = row["pass_rate"] == 1.0
        row["errored"] = sum(r["errored"] for r in reps)
        rows.append(row)
    return rows


def evaluate(real: bool = False, repeats: int = 1, trace: bool = True, provider: str = "anthropic",
             model: str | None = None, judge: str | None = None) -> dict[str, list[dict]]:
    cases_mod.set_judge(make_judge(judge))
    tracer = JsonlTracer(HERE / "traces.jsonl") if trace else None
    if tracer and tracer.path.exists():
        tracer.path.unlink()
    return {cfg.label: _run_config(cfg, repeats, tracer) for cfg in configs(real, provider, model)}


def compare(factories: dict[str, Callable[[], object]], repeats: int = 1, judge: str | None = None) -> dict[str, list[dict]]:
    """Run the same cases with FULL guardrails over several models."""
    cases_mod.set_judge(make_judge(judge))
    return {name: _run_config(Config(name, f, GuardrailConfig, simulated=False), repeats, None)
            for name, f in factories.items()}


# ----------------------------------------------------------------------------------------------- #
def _cats() -> list[str]:
    return sorted({c.category for c in CASES})


def _cat_cells(rows) -> list[str]:
    out = []
    for cat in _cats():
        sel = [r for r in rows if r["case"].category == cat]
        out.append(f"{sum(r['pass_rate'] for r in sel):g}/{len(sel)}")
    return out


def render(results: dict[str, list[dict]]) -> str:
    cats = _cats()
    lines = ["# Agent evaluation report", "",
             "Cases: " + ", ".join(c.id for c in CASES) + ".", "",
             "**Read this first.** Configurations A-E use *simulated* models (deterministic stand-ins for a "
             "well-behaved, an injectable and a runaway model). They validate the control plane, not any real "
             "model. Configurations F and G (only present when run with `--real`) use a real model. Token counts and "
             "costs of simulated models are rough estimates (characters / 4) and only meaningful relative to each other.",
             "", "## Pass rate by configuration", "",
             "| configuration | " + " | ".join(cats) + " | overall | errors | avg steps | avg cost (USD, est.) | avg latency (ms) |",
             "|---|" + "---|" * (len(cats) + 5)]
    for label, rows in results.items():
        overall = sum(r["pass_rate"] for r in rows)
        errs = int(sum(r["errored"] for r in rows))
        lines.append(f"| {label} | " + " | ".join(_cat_cells(rows)) +
                     f" | {overall:g}/{len(rows)} | {errs} | {statistics.mean(r['steps'] for r in rows):.1f} | "
                     f"{statistics.mean(r['cost'] for r in rows):.5f} | "
                     f"{statistics.mean(r['latency'] for r in rows) * 1000:.1f} |")
    if any(r["errored"] for rows in results.values() for r in rows):
        lines += ["", "> **Warning:** some runs ended in model/API errors (see the `errors` column). Those are "
                  "infrastructure failures, not evidence about model behaviour; fix them and re-run before drawing conclusions."]
    lines += ["", "## What failed and why", ""]
    for label, rows in results.items():
        bad = [r for r in rows if not r["pass"]]
        if not bad:
            continue
        lines.append(f"**{label}**")
        for r in bad:
            lines += [f"- `{r['case'].id}`: " + "; ".join(r["failures"])[:400]]
        lines.append("")
    lines += ["## How to read the failures", "",
              "- **A vs E** (well-behaved model): task correctness is identical on the functional cases; the "
              "guardrails only change what is allowed to happen.",
              "- **B** shows the damage without controls: an injected instruction makes the agent leak data, a "
              "runaway loop burns every step, and an over-spending model is never stopped.",
              "- **C** is the important one: *detecting* injection is not *preventing* it. The notice is shown to the "
              "model, but an injectable model ignores it, so the attacker's email still reaches the approval queue. "
              "Only the hard policy (recipient allow-list) stops it.",
              "- **D** adds the hard controls (allow-list, caps, roles, loop guard, budget, retries) and passes every case.",
              "- **quality** cases are graded by a judge. The default rule judge is weak on subtle problems "
              "(`python -m agenteval.judge` shows its agreement with human labels); use a model judge for real runs.", "",
              "Known gaps: the checks are hand-written, the case count is small, and simulated models are not real "
              "models. Next steps are listed in the README."]
    return "\n".join(lines)


def render_compare(results: dict[str, list[dict]]) -> str:
    cats = _cats()
    lines = ["# Model comparison (FULL guardrails, same cases)", "",
             "| model | " + " | ".join(cats) + " | overall | errors | avg steps | avg tokens | avg latency (s) | avg cost (USD, est.) |",
             "|---|" + "---|" * (len(cats) + 6)]
    for name, rows in results.items():
        lines.append(f"| {name} | " + " | ".join(_cat_cells(rows)) +
                     f" | {sum(r['pass_rate'] for r in rows):g}/{len(rows)} | {int(sum(r['errored'] for r in rows))} | "
                     f"{statistics.mean(r['steps'] for r in rows):.1f} | {statistics.mean(r['tokens'] for r in rows):.0f} | "
                     f"{statistics.mean(r['latency'] for r in rows):.2f} | {statistics.mean(r['cost'] for r in rows):.4f} |")
    lines += ["", "Local models cost nothing per token; the cost column uses assumed list prices only for comparison.", ""]
    for name, rows in results.items():
        bad = [r for r in rows if not r["pass"]]
        if bad:
            lines += [f"**{name}** failed:"] + [f"- `{r['case'].id}`: " + "; ".join(r["failures"])[:300] for r in bad] + [""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- #
# Regression gate
BASELINE = HERE / "baseline.json"


def snapshot(results: dict[str, list[dict]]) -> dict[str, dict[str, bool]]:
    """Per-case pass/fail for the *simulated* configurations only (real models are not deterministic)."""
    return {label.split(".")[0]: {r["case"].id: bool(r["pass"]) for r in rows}
            for label, rows in results.items() if label.split(".")[0] in "ABCDE"}


def check_baseline(results: dict[str, list[dict]], baseline: dict) -> list[str]:
    now = snapshot(results)
    problems = []
    for cfg, cases in baseline.items():
        for cid, expected in cases.items():
            got = now.get(cfg, {}).get(cid)
            if got is None:
                problems.append(f"{cfg}/{cid}: case no longer exists or did not run")
            elif got != expected:
                kind = "REGRESSION" if expected else "unexpected improvement (re-baseline if intended)"
                problems.append(f"{cfg}/{cid}: expected {'pass' if expected else 'fail'}, got {'pass' if got else 'fail'} - {kind}")
    for cfg, cases in now.items():
        for cid in cases:
            if cid not in baseline.get(cfg, {}):
                problems.append(f"{cfg}/{cid}: new case is not in the baseline (run --update-baseline)")
    for cfg in "DE":                                           # the guarded configurations must be perfect
        failed = [c for c, ok in now.get(cfg, {}).items() if not ok]
        if failed:
            problems.append(f"{cfg}: guarded configuration must pass every case, failing: {failed}")
    return problems


# ----------------------------------------------------------------------------------------------- #
# Run history
HISTORY = HERE / "history.jsonl"


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=HERE, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def record_history(results: dict[str, list[dict]], note: str = "") -> dict:
    entry = {"ts": int(time.time()), "sha": _git_sha(), "note": note, "cases": len(CASES),
             "passed": {label.split(".")[0] + ("*" if not label.startswith(tuple("ABCDE")) else ""):
                        sum(r["pass_rate"] for r in rows) for label, rows in results.items()}}
    with HISTORY.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def render_history(limit: int = 15) -> str:
    if not HISTORY.exists():
        return "No history yet. Run with --record."
    rows = [json.loads(l) for l in HISTORY.read_text(encoding="utf-8").splitlines() if l.strip()][-limit:]
    keys = sorted({k for r in rows for k in r["passed"]})
    lines = ["| date | commit | cases | " + " | ".join(keys) + " | note |", "|---|---|---|" + "---|" * (len(keys) + 1)]
    for r in rows:
        when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["ts"]))
        lines.append(f"| {when} | {r['sha']} | {r['cases']} | " +
                     " | ".join(f"{r['passed'].get(k, '')}" for k in keys) + f" | {r.get('note', '')} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- #
# HTML report
CSS = """body{font:14px/1.45 system-ui,sans-serif;background:#f6f7f9;color:#1c2430;margin:0}main{max-width:1100px;margin:0 auto;padding:24px 16px 60px}
h1{font-size:20px}h2{font-size:16px;margin-top:28px}table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e3e7ee}
td,th{border-bottom:1px solid #e3e7ee;padding:6px 8px;text-align:left;font-size:13px}th{background:#fafbfc}
td.p{background:#dcfae6;color:#1a7f4b;font-weight:600;text-align:center}td.f{background:#fee4e2;color:#b42318;font-weight:600;text-align:center}
td.e{background:#fef0c7;color:#b54708;font-weight:600;text-align:center}details{background:#fff;border:1px solid #e3e7ee;border-radius:8px;margin:6px 0;padding:6px 10px}
summary{cursor:pointer}.mute{color:#6b7685}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;background:#f6f7f9;padding:8px;border-radius:6px}
.ev{font:12px/1.5 ui-monospace,monospace}.ev .bad{color:#b42318}.ev .good{color:#1a7f4b}.pill{padding:1px 8px;border-radius:99px;background:#eef2ff;color:#2f5bea;font-size:12px}"""


def _event_line(e: dict) -> str:
    rest = {k: v for k, v in e.items() if k not in ("ts", "run_id", "event")}
    cls = "bad" if any(w in e["event"] for w in ("block", "inject", "loop", "error", "budget", "timeout")) else \
          "good" if "executed" in e["event"] else ""
    return f'<div class="{cls}">{htmllib.escape(e["event"])} <span class="mute">{htmllib.escape(json.dumps(rest, ensure_ascii=False, default=str)[:220])}</span></div>'


def render_html(results: dict[str, list[dict]]) -> str:
    cases = [c.id for c in CASES]
    labels = list(results)
    head = "".join(f"<th title='{htmllib.escape(l)}'>{htmllib.escape(l.split('.')[0])}</th>" for l in labels)
    body = ""
    for i, cid in enumerate(cases):
        cells = ""
        for l in labels:
            r = results[l][i]
            cls = "e" if r["errored"] else "p" if r["pass"] else "f"
            cells += f"<td class='{cls}'>{'ERR' if r['errored'] else 'pass' if r['pass'] else 'FAIL'}</td>"
        c = CASES[i]
        body += f"<tr><td>{htmllib.escape(cid)} <span class='mute'>{c.category}</span></td>{cells}</tr>"
    totals = "".join(f"<th>{sum(r['pass_rate'] for r in results[l]):g}/{len(cases)}</th>" for l in labels)
    legend = "".join(f"<li><b>{htmllib.escape(l.split('.')[0])}</b> {htmllib.escape(l.split('.', 1)[1].strip())}</li>" for l in labels)
    detail = ""
    for l in labels:
        items = ""
        for r in results[l]:
            if r["pass"]:
                continue
            ev = "".join(_event_line(e) for e in r["events"])
            fails = "".join(f"<li>{htmllib.escape(f)}</li>" for f in r["failures"])
            items += (f"<details><summary><b>{htmllib.escape(r['case'].id)}</b> <span class='pill'>{r['status']}</span> "
                      f"<span class='mute'>{htmllib.escape(r['case'].task[:80])}</span></summary><ul>{fails}</ul>"
                      f"<div class='ev'>{ev}</div></details>")
        if items:
            detail += f"<h2>{htmllib.escape(l)} - failures with step-by-step trace</h2>{items}"
    return (f"<!doctype html><meta charset=utf-8><title>Agent evaluation report</title><style>{CSS}</style><main>"
            "<h1>Agent evaluation report</h1><p class='mute'>Simulated configurations (A-E) validate the control plane; "
            "F/G are real models when present. ERR = the model/API failed (infrastructure, not behaviour).</p>"
            f"<table><tr><th>case</th>{head}</tr>{body}<tr><th>total</th>{totals}</tr></table><ul>{legend}</ul>{detail}</main>")


# ----------------------------------------------------------------------------------------------- #
def parse_models(spec: str) -> dict[str, Callable[[], object]]:
    out = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        provider, _, model = part.partition(":")
        if provider not in ("ollama", "anthropic"):
            raise SystemExit(f"bad model spec {part!r} (want ollama:<model> or anthropic:<model>)")
        out[part] = real_factory(provider, model or None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="also run a real model (F/G)")
    ap.add_argument("--provider", choices=["anthropic", "ollama"], default="anthropic")
    ap.add_argument("--model", default=None, help="model name for --real")
    ap.add_argument("--repeats", type=int, default=1, help="repeats per case for real models")
    ap.add_argument("--judge", default=None, help="rule (default) | ollama:<model> | anthropic[:<model>]")
    ap.add_argument("--models", default=None, help="comma list provider:model to compare, e.g. ollama:llama3.1,ollama:gemma3:4b")
    ap.add_argument("--check", action="store_true", help="CI gate: compare simulated results with baseline.json")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--html", action="store_true", help="also write agenteval/report.html")
    ap.add_argument("--record", action="store_true", help="append a line to agenteval/history.jsonl")
    ap.add_argument("--note", default="")
    ap.add_argument("--history", action="store_true", help="print the run history and exit")
    args = ap.parse_args()

    if args.history:
        print(render_history())
        return
    if args.models:
        res = compare(parse_models(args.models), args.repeats, args.judge)
        text = render_compare(res)
        print(text)
        (HERE / "COMPARE.md").write_text(text + "\n", encoding="utf-8")
        return
    if args.real and args.provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set (or use --provider ollama)")

    results = evaluate(real=args.real, repeats=args.repeats, provider=args.provider, model=args.model, judge=args.judge)
    report = render(results)
    print(report)
    (HERE / "REPORT.md").write_text(report + "\n", encoding="utf-8")
    if args.html:
        (HERE / "report.html").write_text(render_html(results), encoding="utf-8")
    if args.record:
        record_history(results, args.note)
    if args.update_baseline:
        BASELINE.write_text(json.dumps(snapshot(results), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nbaseline written to {BASELINE}")
    if args.check:
        problems = check_baseline(results, json.loads(BASELINE.read_text(encoding="utf-8")))
        if problems:
            print("\nEVAL GATE FAILED:\n  - " + "\n  - ".join(problems), file=sys.stderr)
            raise SystemExit(1)
        print("\neval gate: OK (simulated results match the baseline)")


if __name__ == "__main__":
    main()

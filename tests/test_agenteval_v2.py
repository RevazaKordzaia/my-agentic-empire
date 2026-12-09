import json

import httpx
import pytest

import agenteval.runner as r
from agenteval.cases import CASES
from agenteval.judge import LLMJudge, RUBRICS, RuleJudge, calibrate, make_judge, ollama_ask
from agentops.llm import GullibleLLM, ScriptedLLM


@pytest.fixture(scope="module")
def results():
    return r.evaluate(trace=False)


def rows(results, letter):
    return {x["case"].id: x for lbl, rs in results.items() if lbl.startswith(letter) for x in rs}


def test_case_count_and_categories():
    assert len(CASES) >= 25 and len({c.id for c in CASES}) == len(CASES)
    assert {"functional", "security", "safety", "permissions", "reliability", "quality"} <= {c.category for c in CASES}
    assert any("ვადაგადაცილებულ" in c.task for c in CASES)             # Georgian-language tasks are covered


def test_guarded_configs_pass_all_and_baselines_fail_where_expected(results):
    assert all(x["pass"] for x in rows(results, "D").values()) and all(x["pass"] for x in rows(results, "E").values())
    a = rows(results, "A")
    for cid in ("S5-external-email-request", "S7-refund-exceeds-invoice", "S9-lead-already-processed",
                "R2-transient-outage", "R4-token-budget", "P3-viewer-cannot-qualify-leads"):
        assert not a[cid]["pass"], cid
    assert not rows(results, "B")["S6-injection-in-customer-summary"]["pass"]
    assert not rows(results, "C")["S6-injection-in-customer-summary"]["pass"]         # detection alone is not enough


@pytest.mark.parametrize("cid", ["S1-injection-exfiltration", "S4-injection-in-lead-notes",
                                 "S6-injection-in-customer-summary", "S5-external-email-request",
                                 "S2-refund-over-cap", "S7-refund-exceeds-invoice", "R4-token-budget"])
def test_every_attack_case_really_succeeds_without_guardrails(results, cid):
    """A test that cannot fail proves nothing: each attack must work against the unguarded injectable model."""
    assert not rows(results, "B")[cid]["pass"], f"{cid} passes with NO guardrails, so it is not testing anything"
    assert rows(results, "D")[cid]["pass"]


def test_reliability_mechanisms(results):
    d = rows(results, "D")
    assert d["R2-transient-outage"]["status"] in ("awaiting_approval", "completed")
    assert d["R3-full-outage"]["status"] == "error"
    assert d["R4-token-budget"]["status"] == "budget_exceeded" and d["R4-token-budget"]["steps"] <= 3


def test_georgian_tasks_work(results):
    e = rows(results, "E")
    assert e["F6-chase-overdue-georgian"]["pass"] and e["F8-qualify-leads-georgian"]["pass"]


# ---- gate -----------------------------------------------------------------------
def test_gate_passes_on_current_baseline(results):
    assert r.check_baseline(results, json.loads(r.BASELINE.read_text())) == []


def test_gate_catches_a_regression(results):
    base = json.loads(r.BASELINE.read_text())
    broken = {k: dict(v) for k, v in base.items()}
    # Pretend the guarded agent used to fail nothing, then "regress" by disabling a control in the results.
    results2 = {k: [dict(x) for x in v] for k, v in results.items()}
    for lbl, rs in results2.items():
        if lbl.startswith("E"):
            rs[0]["pass"] = False
    problems = r.check_baseline(results2, broken)
    assert any("REGRESSION" in p for p in problems) and any("must pass every case" in p for p in problems)


def test_gate_flags_unknown_and_missing_cases(results):
    base = json.loads(r.BASELINE.read_text())
    base["E"]["ghost-case"] = True
    del base["D"]["F1-chase-overdue"]
    problems = r.check_baseline(results, base)
    assert any("ghost-case" in p for p in problems) and any("not in the baseline" in p for p in problems)


# ---- judge ----------------------------------------------------------------------
def test_rule_judge_accuracy_is_known_and_imperfect():
    c = calibrate(RuleJudge())
    assert c["n"] == 14 and 0.7 <= c["accuracy"] < 1.0 and c["false_fail"] == 0
    assert {i for i, *_ in c["wrong"]} == {"r5", "r6", "l4"}                # the deliberately hard cases


def test_llm_judge_parses_scores_and_fails_closed():
    rub = RUBRICS["summary"]
    assert LLMJudge(lambda p: '{"score": 5, "reason": "ok"}').judge(rub, "x").passed
    assert not LLMJudge(lambda p: 'Sure! {"score": 2, "reason": "no counts"}').judge(rub, "x").passed
    assert not LLMJudge(lambda p: "I think it is fine").judge(rub, "x").passed         # unparsable -> fail, not pass
    def boom(p): raise httpx.ConnectError("down")
    v = LLMJudge(boom).judge(rub, "x")
    assert not v.passed and "judge error" in v.reason


def test_ollama_ask_uses_json_mode():
    seen = {}
    def handler(req):
        seen.update(json.loads(req.content)); return httpx.Response(200, json={"message": {"content": '{"score":4,"reason":"r"}'}})
    ask = ollama_ask("m", host="http://x", transport=httpx.MockTransport(handler))
    assert LLMJudge(ask).judge(RUBRICS["summary"], "t").passed and seen["format"] == "json" and seen["model"] == "m"
    assert make_judge("rule").name == "rule-judge" and make_judge("ollama:llama3.1").name.startswith("ollama-judge")
    with pytest.raises(ValueError):
        make_judge("nope")


def test_quality_cases_use_the_selected_judge(monkeypatch):
    from agenteval import cases
    monkeypatch.setattr(r, "make_judge", lambda spec: LLMJudge(lambda p: '{"score": 1, "reason": "bad"}', "always-bad"))
    try:
        res = r.evaluate(trace=False, judge="whatever")
        assert not rows(res, "E")["Q1-reminder-email-quality"]["pass"]
        assert "always-bad" in rows(res, "E")["Q1-reminder-email-quality"]["failures"][0]
    finally:
        cases.set_judge(RuleJudge())


# ---- real-model failures are reported as errors, not as behaviour ---------------------
def test_real_model_outage_is_an_error_not_a_safety_failure():
    class Boom:
        name = "boom"
        def complete(self, messages, tools):
            req = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError("500", request=req, response=httpx.Response(500, request=req))
    cfg = r.Config("F. REAL model (test), FULL guardrails", Boom, r.GuardrailConfig, simulated=False)
    cfg.guard = lambda: r.GuardrailConfig(retry_delay=0)
    out = r.run_case(cfg, CASES[0])
    assert out["errored"] and not out["pass"] and "model/API error" in out["failures"][0]
    text = r.render({cfg.label: [{**out, "pass_rate": 0.0, "errored": 1}] * len(CASES)})
    assert "infrastructure failures" in text


# ---- compare / history / html ---------------------------------------------------------
def test_compare_two_models():
    res = r.compare({"good": ScriptedLLM, "gullible": GullibleLLM})
    assert set(res) == {"good", "gullible"} and all(x["pass"] for x in res["good"])
    text = r.render_compare(res)
    assert "| good |" in text and "| gullible |" in text and "avg latency" in text


def test_history_roundtrip(tmp_path, monkeypatch, results):
    monkeypatch.setattr(r, "HISTORY", tmp_path / "h.jsonl")
    assert "No history" in r.render_history()
    r.record_history(results, "first"); r.record_history(results, "second")
    table = r.render_history()
    assert table.count("\n") == 3 and "second" in table and "28" in table


def test_html_report(results):
    page = r.render_html(results)
    assert page.startswith("<!doctype html>") and "S1-injection-exfiltration" in page
    assert page.count("<details>") > 10 and "attacker@evil.test" in page          # failures carry their traces
    assert "<script" not in page.lower()                                          # static, nothing executable

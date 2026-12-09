"""Deterministic lead scoring used as the reference rule (and by the offline scripted model)."""
from __future__ import annotations

TARGET_MARKETS = {"GE", "AM", "AZ", "TR"}


def score_lead(lead: dict) -> int:
    score = 0
    score += 2 if lead["employees"] >= 50 else 1 if lead["employees"] >= 10 else 0
    score += 2 if lead["budget_usd"] >= 10_000 else 1 if lead["budget_usd"] >= 3_000 else 0
    score += 1 if lead["country"] in TARGET_MARKETS else 0
    score += 1 if lead["source"] in {"referral", "webinar"} else 0
    return score


def decide(lead: dict) -> str:
    s = score_lead(lead)
    return "qualified" if s >= 4 else "nurture" if s >= 2 else "disqualified"

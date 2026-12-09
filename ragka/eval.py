"""Retrieval + answer evaluation on a small labelled set (Georgian and English).

Run:  python -m ragka.eval                          -> prints a report and writes ragka/EVAL.md
      python -m ragka.eval --embedder ollama:bge-m3 -> same, with a real multilingual embedder

The set is deliberately small and hand-written; treat numbers as a regression baseline, not a benchmark.
Cross-lingual questions are listed separately because the offline hashed n-gram embedder cannot
match across languages; swap in a multilingual embedder to fix that.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .embeddings import make_embedder
from .rag import RAGService

ANON: set[str] = set()      # evaluation is done as an anonymous user: confidential documents must stay invisible

# (question, expected_doc, fact_that_must_appear_in_answer)
SAME_LANGUAGE = [
    ("რამდენი დღე ანაზღაურებადი შვებულება აქვს თანამშრომელს წელიწადში?", "leave_policy_ka", "24"),
    ("რამდენი დღით ადრე უნდა გავაგზავნო შვებულების მოთხოვნა?", "leave_policy_ka", "14"),
    ("რა არის სასტუმროს ღამისთევის ლიმიტი?", "expense_policy_ka", "200"),
    ("რამდენ დღეში ანაზღაურდება მივლინების ხარჯები?", "expense_policy_ka", "10"),
    ("ვინ უნდა დაამტკიცოს 500 ლარზე მეტი ხარჯი?", "expense_policy_ka", "ხელმძღვანელ"),
    ("როდის უნდა ჩატარდეს პირველი შეხვედრა ახალ კლიენტთან?", "client_onboarding_ka", "5"),
    ("რამდენ დღეში მიეწოდება კლიენტს დიაგნოსტიკური ანგარიში?", "client_onboarding_ka", "15"),
    ("საჭიროა თუ არა NDA მონაცემების გაზიარებამდე?", "client_onboarding_ka", "NDA"),
    ("How long must passwords be?", "data_security_en", "14"),
    ("When must a security incident be reported?", "data_security_en", "24 hours"),
    ("How many days per week must employees work from the office?", "remote_work_en", "3 days"),
    ("What are the core working hours?", "remote_work_en", "11:00"),
    ("How many days can I work remotely from abroad?", "remote_work_en", "20"),
    ("Can client data be pasted into public AI tools?", "data_security_en", "never"),
]
CROSS_LINGUAL = [
    ("How many days of paid leave do employees get per year?", "leave_policy_ka", "24"),
    ("მჭირდება თუ არა მრავალფაქტორიანი ავთენტიფიკაცია?", "data_security_en", "multi-factor"),
]
# (question, groups of the asker, expected doc that must / must not be used)
ACCESS = [
    ("What is the monthly range for senior engineers?", {"hr"}, True),
    ("What is the monthly range for senior engineers?", {"staff"}, False),
    ("What is the monthly range for senior engineers?", set(), False),
    ("What is the monthly range for senior engineers?", {"admin"}, True),
]
OUT_OF_SCOPE = [
    "როგორია ამინდი თბილისში?",
    "What is the CEO's salary?",
    "რა არის კომპანიის წლიური შემოსავალი?",
    "Who won the 2022 World Cup?",
    "როგორ მოვამზადო ხაჭაპური?",
    "What is the office wifi password?",
]


def score(svc: RAGService, items):
    hit1 = hit3 = answered_ok = 0
    rr = 0.0
    misses = []
    for q, doc, fact in items:
        hits = svc.retrieve(q, 5, groups=ANON)
        docs = []
        for c, _ in hits:
            if c.doc_id not in docs:
                docs.append(c.doc_id)
        rank = docs.index(doc) + 1 if doc in docs else None
        hit1 += rank == 1
        hit3 += rank is not None and rank <= 3
        rr += 1 / rank if rank else 0
        ans = svc.answer(q, groups=ANON)
        ok = (not ans.abstained) and fact.lower() in ans.text.lower()
        answered_ok += ok
        if not (rank == 1 and ok):
            misses.append((q, doc, rank, "abstained" if ans.abstained else ("wrong/missing fact" if not ok else "ok")))
    n = len(items)
    return {"n": n, "hit@1": hit1 / n, "hit@3": hit3 / n, "mrr": rr / n, "answer_ok": answered_ok / n, "misses": misses}


def abstain_rate(svc: RAGService) -> tuple[float, list[str]]:
    failed = [q for q in OUT_OF_SCOPE if not svc.answer(q, groups=ANON).abstained]
    return 1 - len(failed) / len(OUT_OF_SCOPE), failed


def access_control(svc: RAGService) -> tuple[int, list[str]]:
    bad = []
    for q, groups, should_see in ACCESS:
        a = svc.answer(q, groups=groups)
        saw = (not a.abstained) and any(c.doc_id == "salary_bands_hr_en" for c in a.citations)
        leaked = any("salary_bands_hr_en" in c.doc_id or "5,500" in c.snippet for c in a.citations) or "5,500" in a.text
        if saw != should_see or (not should_see and leaked):
            bad.append(f"groups={sorted(groups)} saw={saw} expected={should_see}")
    return len(ACCESS) - len(bad), bad


def build(threshold: float, embedder_spec: str | None, hybrid: bool) -> RAGService:
    svc = RAGService(embedder=make_embedder(embedder_spec), min_score=threshold, hybrid=hybrid)
    svc.ingest_directory(Path(__file__).parent / "sample_docs")
    return svc


def run(threshold: float = 0.25, embedder_spec: str | None = None) -> str:
    label = embedder_spec or "hashed n-gram (offline)"
    rows = {}
    for name, hybrid in (("vector only", False), ("hybrid (vector + BM25 + rerank)", True)):
        svc = build(threshold, embedder_spec, hybrid)
        rows[name] = (score(svc, SAME_LANGUAGE), score(svc, CROSS_LINGUAL), abstain_rate(svc))
    svc = build(threshold, embedder_spec, True)
    n_chunks = len(svc.store.all_chunks())
    ok, bad = access_control(svc)

    lines = [f"# ragka evaluation (embedder: {label}, extractive generator)\n",
             f"Corpus: 6 documents (one HR-only), {n_chunks} chunks. Abstention threshold: {threshold}. "
             "Evaluated as an anonymous user, so the HR-only document must never be retrieved.\n",
             "| retrieval | set | n | hit@1 | hit@3 | MRR | answer has key fact |", "|---|---|---|---|---|---|---|"]
    for name, (same, cross, _) in rows.items():
        for setname, r in (("same-language", same), ("cross-lingual", cross)):
            lines.append(f"| {name} | {setname} | {r['n']} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['mrr']:.2f} | {r['answer_ok']:.2f} |")
    lines += ["", "| retrieval | out-of-scope correctly refused |", "|---|---|"]
    for name, (_, _, (abst, failed)) in rows.items():
        lines.append(f"| {name} | {abst:.2f} ({len(OUT_OF_SCOPE) - len(failed)}/{len(OUT_OF_SCOPE)}) |")
    lines += ["", f"Access control: {ok}/{len(ACCESS)} checks passed" + ("" if not bad else " - FAILURES: " + "; ".join(bad)), ""]

    hy_same, hy_cross, (_, hy_failed) = rows["hybrid (vector + BM25 + rerank)"]
    if hy_failed:
        lines += ["Hybrid still answers questions it should refuse:"] + [f"- {q}" for q in hy_failed] + [""]
    for name, r in (("same-language", hy_same), ("cross-lingual", hy_cross)):
        if r["misses"]:
            lines.append(f"Hybrid misses in {name} set:")
            lines += [f"- {q} (expected {d}, rank {rk}, {why})" for q, d, rk, why in r["misses"]] + [""]

    lines.append("Threshold sweep, hybrid (in-scope answered vs out-of-scope refused):")
    lines += ["", "| threshold | same-language answered ok | out-of-scope refused |", "|---|---|---|"]
    for t in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        s = build(t, embedder_spec, True)
        lines.append(f"| {t:.2f} | {score(s, SAME_LANGUAGE)['answer_ok']:.2f} | {abstain_rate(s)[0]:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=None, help="hashed (default) | ollama:bge-m3 | st:<model>")
    args = ap.parse_args()
    report = run(embedder_spec=args.embedder)
    print(report)
    name = "EVAL.md" if not args.embedder else f"EVAL-{args.embedder.replace(':', '-').replace('/', '_')}.md"
    (Path(__file__).parent / name).write_text(report + "\n", encoding="utf-8")

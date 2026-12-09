"""Retrieval + answer evaluation on a small labelled set (Georgian and English).

Run:  python -m ragka.eval            -> prints a report and writes ragka/EVAL.md

The set is deliberately small and hand-written; treat numbers as a regression baseline, not a benchmark.
Cross-lingual questions are listed separately because the offline hashed n-gram embedder cannot
match across languages; swap in a multilingual embedder to fix that.
"""
from __future__ import annotations

from pathlib import Path

from .rag import RAGService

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
        hits = svc.retrieve(q, 5)
        docs = []
        for c, _ in hits:
            if c.doc_id not in docs:
                docs.append(c.doc_id)
        rank = docs.index(doc) + 1 if doc in docs else None
        hit1 += rank == 1
        hit3 += rank is not None and rank <= 3
        rr += 1 / rank if rank else 0
        ans = svc.answer(q)
        ok = (not ans.abstained) and fact.lower() in ans.text.lower()
        answered_ok += ok
        if not (rank == 1 and ok):
            misses.append((q, doc, rank, "abstained" if ans.abstained else ("wrong/missing fact" if not ok else "ok")))
    n = len(items)
    return {"n": n, "hit@1": hit1 / n, "hit@3": hit3 / n, "mrr": rr / n, "answer_ok": answered_ok / n, "misses": misses}


def abstain_rate(svc: RAGService) -> tuple[float, list[str]]:
    failed = [q for q in OUT_OF_SCOPE if not svc.answer(q).abstained]
    return 1 - len(failed) / len(OUT_OF_SCOPE), failed


def run(threshold: float = 0.25) -> str:
    svc = RAGService(min_score=threshold)
    n_chunks = svc.ingest_directory(Path(__file__).parent / "sample_docs")
    same, cross = score(svc, SAME_LANGUAGE), score(svc, CROSS_LINGUAL)
    abst, failed = abstain_rate(svc)

    lines = [f"# ragka evaluation (offline hashed n-gram embedder, extractive generator)\n",
             f"Corpus: 5 documents, {n_chunks} chunks. Abstention threshold: {threshold}.\n",
             "| set | n | hit@1 | hit@3 | MRR | answer contains key fact |", "|---|---|---|---|---|---|"]
    for name, r in (("same-language", same), ("cross-lingual", cross)):
        lines.append(f"| {name} | {r['n']} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['mrr']:.2f} | {r['answer_ok']:.2f} |")
    lines += ["", f"Out-of-scope abstention: {abst:.2f} ({len(OUT_OF_SCOPE) - len(failed)}/{len(OUT_OF_SCOPE)} correctly refused)", ""]
    if failed:
        lines.append("Questions that should have been refused but were answered:")
        lines += [f"- {q}" for q in failed] + [""]
    for name, r in (("same-language", same), ("cross-lingual", cross)):
        if r["misses"]:
            lines.append(f"Misses in {name} set:")
            lines += [f"- {q} (expected {d}, rank {rk}, {why})" for q, d, rk, why in r["misses"]] + [""]

    lines.append("Threshold sweep (in-scope answered vs out-of-scope refused):")
    lines += ["", "| threshold | same-language answered ok | out-of-scope refused |", "|---|---|---|"]
    for t in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        s = RAGService(min_score=t)
        s.ingest_directory(Path(__file__).parent / "sample_docs")
        lines.append(f"| {t:.2f} | {score(s, SAME_LANGUAGE)['answer_ok']:.2f} | {abstain_rate(s)[0]:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    report = run()
    print(report)
    (Path(__file__).parent / "EVAL.md").write_text(report + "\n", encoding="utf-8")
